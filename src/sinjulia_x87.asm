; Authentic 80-bit x87 extended-precision SinJulia row kernel (MASM x64).
;
; Mirrors AIDA64 aida_bench64.dll's X87_fcomi_w/fscale kernel (0x527f80) and
; its x87 control-word / REAL10 setup helpers (0x441400, 0x527b60):
;   1. Saves caller x87 FCW and enables 64-bit mantissa / 80-bit extended
;      precision (PC = 11b, RC = 00b round-to-nearest-even, exceptions masked).
;   2. Widens row view parameters (xr0, xi0, crx, cix, cre, cim) from IEEE-754
;      double to 80-bit REAL10 (tbyte) slots on the stack and steps (xr, xi)
;      in 80-bit precision across columns.
;   3. Evaluates exp(im) via fldl2e + fist/fisub + f2xm1 + direct REAL10 2^k
;      construction (avoiding slow microcoded fscale), derives
;      cosh(im) = 0.5*(e^{im} + e^{-im}) and sinh(im) = 0.5*(e^{im} - e^{-im}),
;      computes sin(re), cos(re) via fsincos, and checks escape predicates
;      wr + wi >= 64.0f and |nim| >= 708.390625 via fcomip.
;   4. Empties the x87 stack and restores the caller's original x87 FCW.

OPTION CASEMAP:NONE

_RDATA SEGMENT READONLY ALIGN(16) 'CONST'
kTComp  DQ 04086232000000000h   ; 708.390625 (exact: 45337 / 64)
kHalf   DD 03F000000h           ; 0.5f
kTSum   DD 042800000h           ; 64.0f
_RDATA ENDS

_TEXT SEGMENT

; extern "C" void cst_sinjulia_row_x87(const SinJuliaRowArgs* args, float* out_row);
;   rcx = args:
;     +00h double xr0
;     +08h double xi0
;     +10h double crx
;     +18h double cix
;     +20h double cre
;     +28h double cim
;     +30h float  inv_iter
;     +34h int32  width
;     +38h int32  max_iter
;   rdx = out_row (float*)
PUBLIC cst_sinjulia_row_x87
cst_sinjulia_row_x87 PROC FRAME
    push    rbx
    .pushreg rbx
    push    rsi
    .pushreg rsi
    push    rdi
    .pushreg rdi
    sub     rsp, 0A0h
    .allocstack 0A0h
    .endprolog

    mov     ebx, dword ptr [rcx + 34h]      ; width
    test    ebx, ebx
    jle     done_no_x87

    mov     r9d, dword ptr [rcx + 38h]      ; max_iter
    test    r9d, r9d
    jle     zero_row

    movss   xmm1, dword ptr [rcx + 30h]     ; inv_iter
    mov     rdi, rdx                        ; out_row

    ; Save caller x87 FCW and switch to 80-bit extended precision (PC=11b, RC=00b).
    fnstcw  word ptr [rsp + 80h]
    movzx   eax, word ptr [rsp + 80h]
    and     ax, 0F0FFh
    or      ax, 0033Fh
    mov     word ptr [rsp + 82h], ax
    fldcw   word ptr [rsp + 82h]

    ; Widen double parameters into 80-bit REAL10 slots (like 0x527b60).
    fld     qword ptr [rcx + 00h]
    fstp    tbyte ptr [rsp + 20h]           ; xr
    fld     qword ptr [rcx + 08h]
    fstp    tbyte ptr [rsp + 30h]           ; xi
    fld     qword ptr [rcx + 10h]
    fstp    tbyte ptr [rsp + 40h]           ; crx
    fld     qword ptr [rcx + 18h]
    fstp    tbyte ptr [rsp + 50h]           ; cix
    fld     qword ptr [rcx + 20h]
    fstp    tbyte ptr [rsp + 60h]           ; cre
    fld     qword ptr [rcx + 28h]
    fstp    tbyte ptr [rsp + 70h]           ; cim

    mov     rsi, 08000000000000000h         ; REAL10 significand for 1.0 * 2^k

    ; Persistent constants at bottom of x87 stack:
    ;   st(0)=cim, st(1)=cre, st(2)=0.5, st(3)=708.390625
    fld     qword ptr [kTComp]
    fld     dword ptr [kHalf]
    fld     tbyte ptr [rsp + 60h]
    fld     tbyte ptr [rsp + 70h]

    ALIGN 16
pixel_loop:
    mov     ecx, r9d                        ; remaining iterations = max_iter
    fld     tbyte ptr [rsp + 20h]           ; re = xr
    fld     tbyte ptr [rsp + 30h]           ; im = xi
    ; Stack at iter_loop entry:
    ;   st(0)=im, st(1)=re, st(2)=cim, st(3)=cre, st(4)=0.5, st(5)=708.390625

    ALIGN 16
iter_loop:
    fldl2e
    fxch    st(1)
    fmulp   st(1), st(0)                    ; y = im * log2(e)
    fist    dword ptr [rsp + 10h]           ; k = round_nearest(y)
    mov     qword ptr [rsp + 00h], rsi      ; mantissa = 1.0
    fisub   dword ptr [rsp + 10h]           ; f = y - k in [-0.5, +0.5]
    mov     eax, dword ptr [rsp + 10h]
    add     eax, 03FFFh                     ; biased REAL10 exponent
    mov     word ptr [rsp + 08h], ax
    f2xm1                                   ; 2^f - 1
    fld1
    faddp   st(1), st(0)                    ; 2^f
    fld     tbyte ptr [rsp + 00h]           ; 2^k
    fmulp   st(1), st(0)                    ; ep = e^{im}

    fld1
    fdiv    st(0), st(1)                    ; em = e^{-im}, st(1)=ep
    fld     st(0)                           ; em, em, ep
    fxch    st(2)                           ; ep, em, em
    fadd    st(1), st(0)                    ; st(1) = ep + em
    fsubrp  st(2), st(0)                    ; st(1) = ep - em, st(0) = ep + em
    fmul    st(0), st(5)                    ; cosh(im) = 0.5 * (ep + em)
    fxch    st(1)
    fmul    st(0), st(5)                    ; sinh(im) = 0.5 * (ep - em)
    fxch    st(2)                           ; st(0)=re, st(1)=cosh(im), st(2)=sinh(im)
    fsincos                                 ; st(0)=cos(re), st(1)=sin(re), st(2)=cosh, st(3)=sinh
    fmulp   st(3), st(0)                    ; st(2) = wi = cos(re)*sinh(im)
    fmulp   st(1), st(0)                    ; st(0) = wr = sin(re)*cosh(im), st(1)=wi
    fxch    st(1)                           ; st(0)=wi, st(1)=wr

    fld     dword ptr [kTSum]               ; 64.0f
    fld     st(2)                           ; wr
    fadd    st(0), st(2)                    ; wr + wi
    fcomip  st(0), st(1)                    ; compare (wr + wi) vs 64.0f
    fstp    st(0)                           ; pop 64.0f
    jae     pixel_done

    ; z' = c * w = (cre*wr - cim*wi) + i*(cre*wi + cim*wr)
    ; Stack here: st(0)=wi, st(1)=wr, st(2)=cim, st(3)=cre, st(4)=0.5, st(5)=708.390625
    fld     st(3)                           ; cre
    fld     st(4)                           ; cre
    fmul    st(0), st(2)                    ; cre * wi
    fxch    st(1)
    fmul    st(0), st(3)                    ; cre * wr
    fxch    st(3)                           ; wr
    fmul    st(0), st(4)                    ; wr * cim
    fxch    st(2)                           ; wi
    fmul    st(0), st(4)                    ; wi * cim
    fsubp   st(3), st(0)                    ; st(2) = cre*wr - wi*cim = nre
    faddp   st(1), st(0)                    ; st(0) = wr*cim + cre*wi = nim, st(1)=nre

    fld     st(0)
    fabs                                    ; |nim|
    fcomip  st(0), st(6)                    ; compare |nim| vs 708.390625
    jae     pixel_done

    dec     ecx
    jne     iter_loop

pixel_done:
    fcompp                                  ; pop (wi, wr) or (nim, nre)

    ; Advance (xr, xi) by (crx, cix) in 80-bit REAL10 precision.
    fld     tbyte ptr [rsp + 40h]
    fld     tbyte ptr [rsp + 20h]
    faddp   st(1), st(0)
    fstp    tbyte ptr [rsp + 20h]

    fld     tbyte ptr [rsp + 50h]
    fld     tbyte ptr [rsp + 30h]
    faddp   st(1), st(0)
    fstp    tbyte ptr [rsp + 30h]

    ; completed_iters = max_iter - ecx
    mov     eax, r9d
    sub     eax, ecx
    xorps   xmm0, xmm0
    cvtsi2ss xmm0, eax
    mulss   xmm0, xmm1
    movss   dword ptr [rdi], xmm0
    add     rdi, 4

    dec     ebx
    jne     pixel_loop

    ; Pop the 4 persistent constants and restore caller's x87 FCW.
    fcompp
    fcompp
    fldcw   word ptr [rsp + 80h]
    jmp     done_no_x87

zero_row:
    xorps   xmm0, xmm0
zero_loop:
    movss   dword ptr [rdx], xmm0
    add     rdx, 4
    dec     ebx
    jne     zero_loop

done_no_x87:
    add     rsp, 0A0h
    pop     rdi
    pop     rsi
    pop     rbx
    ret
cst_sinjulia_row_x87 ENDP

_TEXT ENDS
END

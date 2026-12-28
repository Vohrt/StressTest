// Command line front end entry point.
//
// The single build\cst.exe binary serves both the GUI and the CLI:
// gui/App.xaml.cpp implements wWinMain, attaches a console when command-line
// arguments are present, and dispatches to cst::cli_main() (src/main.cpp).
#pragma once

namespace cst {

int cli_main(int argc, char** argv);

} // namespace cst

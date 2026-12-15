#include "Assembler.h"
#include "GNXWriter.h"

#include <filesystem>
#include <iostream>
#include <string>

static std::string defaultOutput(const std::string &input) {
  size_t dot = input.find_last_of('.');
  return (dot == std::string::npos ? input : input.substr(0, dot)) + ".gnx";
}

int main(int argc, char **argv) {
  std::string output;
  std::string input;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-o") {
      if (++i >= argc) {
        std::cerr << "gsnn-as: -o requires an output path\n";
        return 2;
      }
      output = argv[i];
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "usage: gsnn-as [-o OUTPUT] INPUT.s\n";
      return 0;
    } else if (!input.empty()) {
      std::cerr << "gsnn-as: multiple input files\n";
      return 2;
    } else {
      input = std::move(arg);
    }
  }
  if (input.empty()) {
    std::cerr << "usage: gsnn-as [-o OUTPUT] INPUT.s\n";
    return 2;
  }
  if (output.empty())
    output = defaultOutput(input);

  try {
    auto program = gsnn::as::assembleFile(input);
    gsnn::as::writeGnx(output, program);
    return 0;
  } catch (const gsnn::as::AssemblerError &error) {
    const auto &diagnostic = error.getDiagnostic();
    std::cerr << diagnostic.file;
    if (diagnostic.line)
      std::cerr << ':' << diagnostic.line;
    std::cerr << ": " << diagnostic.message << '\n';
    return 1;
  } catch (const std::exception &error) {
    std::cerr << "gsnn-as: " << error.what() << '\n';
    return 1;
  }
}

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gsnn::as {

struct Symbol {
  uint32_t address = 0;
  std::string name;
};

struct OutputSection {
  uint16_t engine = 0;
  uint16_t section = 0;
  uint32_t startAddress = 0;
  std::vector<uint8_t> contents;
  std::vector<Symbol> symbols;
};

struct Program {
  std::vector<OutputSection> sections;
};

struct Diagnostic {
  std::string file;
  unsigned line = 0;
  std::string message;
};

class AssemblerError : public std::runtime_error {
public:
  AssemblerError(std::string file, unsigned line, std::string message)
      : std::runtime_error(message),
        diagnostic{std::move(file), line, std::move(message)} {}
  const Diagnostic &getDiagnostic() const { return diagnostic; }

private:
  Diagnostic diagnostic;
};

Program assembleFile(const std::string &path);

} // namespace gsnn::as

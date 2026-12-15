#include "GNXWriter.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gsnn::as {
namespace {

constexpr uint32_t kHeaderSize = 20;
constexpr uint32_t kSectionSize = 24;

void put16(std::vector<uint8_t> &out, uint16_t value) {
  out.push_back(static_cast<uint8_t>(value));
  out.push_back(static_cast<uint8_t>(value >> 8));
}
void put32(std::vector<uint8_t> &out, uint32_t value) {
  for (unsigned i = 0; i < 4; ++i)
    out.push_back(static_cast<uint8_t>(value >> (8 * i)));
}

uint32_t symbolEntrySize(const std::string &name) {
  return (10u + static_cast<uint32_t>(name.size())) & ~3u;
}

uint32_t symbolTableSize(const std::vector<Symbol> &symbols) {
  uint32_t size = 0;
  for (const Symbol &symbol : symbols)
    size += symbolEntrySize(symbol.name);
  return size;
}

} // namespace

void writeGnx(const std::string &path, const Program &program) {
  if (program.sections.size() > 0xffff)
    throw std::runtime_error("too many GNX sections");
  std::vector<uint32_t> relativeOffsets;
  relativeOffsets.reserve(program.sections.size());
  uint64_t relativeCursor = 0;
  for (const OutputSection &section : program.sections) {
    if (relativeCursor > 0xffffffffu)
      throw std::runtime_error("GNX section offset overflow");
    relativeOffsets.push_back(static_cast<uint32_t>(relativeCursor));
    relativeCursor += section.contents.size();
    relativeCursor += symbolTableSize(section.symbols);
    if (relativeCursor > 0xffffffffu)
      throw std::runtime_error("GNX file exceeds 32-bit section offsets");
  }

  std::vector<uint8_t> bytes;
  bytes.reserve(static_cast<size_t>(kHeaderSize +
                                    program.sections.size() * kSectionSize +
                                    relativeCursor));
  bytes.insert(bytes.end(), {0x7f, 'G', 'N', 'F'});
  put32(bytes, 1);
  put16(bytes, 2);
  put16(bytes, kHeaderSize);
  put16(bytes, static_cast<uint16_t>(program.sections.size()));
  put16(bytes, kSectionSize);
  put32(bytes, kHeaderSize);

  const uint64_t tableEnd =
      kHeaderSize + program.sections.size() * kSectionSize;
  for (size_t i = 0; i < program.sections.size(); ++i) {
    const OutputSection &section = program.sections[i];
    uint32_t fileOffset = static_cast<uint32_t>(tableEnd + relativeOffsets[i]);
    uint32_t contentSize = static_cast<uint32_t>(section.contents.size());
    put16(bytes, section.engine);
    put16(bytes, section.section);
    put32(bytes, fileOffset);
    put32(bytes, contentSize);
    put32(bytes, section.startAddress);
    put32(bytes, static_cast<uint32_t>(section.symbols.size()));
    put32(bytes, fileOffset + contentSize);
  }

  for (const OutputSection &section : program.sections) {
    bytes.insert(bytes.end(), section.contents.begin(), section.contents.end());
    for (const Symbol &symbol : section.symbols) {
      uint32_t size = symbolEntrySize(symbol.name);
      put16(bytes, static_cast<uint16_t>(size));
      put32(bytes, symbol.address);
      bytes.insert(bytes.end(), symbol.name.begin(), symbol.name.end());
      size_t padding = size - 6 - symbol.name.size();
      bytes.insert(bytes.end(), padding, 0);
    }
  }

  std::filesystem::path output(path);
  std::filesystem::path temporary = output;
  temporary += ".tmp.gsnn-as";
  {
    std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
    if (!stream)
      throw std::runtime_error("cannot open temporary output file '" +
                               temporary.string() + "'");
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    if (!stream)
      throw std::runtime_error("failed to write temporary output file '" +
                               temporary.string() + "'");
  }

  std::error_code error;
  std::filesystem::rename(temporary, output, error);
  if (error) {
    error.clear();
    std::filesystem::remove(output, error);
    error.clear();
    std::filesystem::rename(temporary, output, error);
  }
  if (error) {
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw std::runtime_error("cannot finalize output file '" + path +
                             "': " + error.message());
  }
}

} // namespace gsnn::as

#include "Assembler.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gsnn::as {
namespace {

constexpr std::array<std::string_view, 4> kEngineNames = {
    "input", "filter", "post", "output"};
constexpr std::array<uint32_t, 4> kTextBase = {0x0000, 0x8000, 0x10000,
                                               0x18000};
constexpr std::array<uint32_t, 4> kDataBase = {0x4000, 0xc000, 0x14000,
                                               0x1c000};

const std::unordered_map<std::string, uint16_t> kOpcodes = {
    {"copy", 0x00},   {"copyi", 0x01},  {"copyu", 0x02},  {"copyui", 0x03},
    {"add", 0x04},    {"addi", 0x05},   {"sub", 0x06},    {"subi", 0x07},
    {"shr", 0x08},    {"shri", 0x09},   {"shra", 0x0a},   {"shrai", 0x0b},
    {"shl", 0x0c},    {"shli", 0x0d},   {"mul", 0x0e},    {"muli", 0x0f},
    {"or", 0x10},     {"ori", 0x11},    {"and", 0x12},    {"andi", 0x13},
    {"xor", 0x14},    {"xori", 0x15},   {"cand", 0x16},   {"candi", 0x17},
    {"ld", 0x20},     {"lda", 0x21},    {"ldu", 0x22},    {"st", 0x24},
    {"sta", 0x25},    {"stu", 0x26},    {"j", 0x30},      {"ja", 0x31},
    {"wait", 0x33},   {"call", 0x34},   {"calla", 0x35},  {"input", 0x38},
    {"inputi", 0x39}, {"filter", 0x3a}, {"filteri", 0x3b}, {"post", 0x3c},
    {"posti", 0x3d},  {"output", 0x3e}, {"outputi", 0x3f}};

const std::unordered_map<std::string, uint8_t> kRegisters = {
    {"$r0", 0},   {"$r1", 1},   {"$r2", 2},   {"$r3", 3},
    {"$r4", 4},   {"$r5", 5},   {"$r6", 6},   {"$r7", 7},
    {"$r8", 8},   {"$r9", 9},   {"$r10", 10}, {"$r11", 11},
    {"$r12", 12}, {"$r13", 13}, {"$r14", 14}, {"$r15", 15},
    {"$g0", 16},  {"$g1", 17},  {"$g2", 18},  {"$g3", 19},
    {"$g4", 20},  {"$g5", 21},  {"$g6", 22},  {"$g7", 23},
    {"$g8", 24},  {"$g9", 25},  {"$g10", 26}, {"$g11", 27},
    {"$g12", 28}, {"$g13", 29}, {"$g14", 30}, {"$g15", 31},
    {"$ctr", 8},  {"$base0", 9}, {"$base1", 10}, {"$base2", 11},
    {"$incr0", 12}, {"$incr1", 13}, {"$incr2", 14}, {"$spec", 15}};

const std::unordered_map<std::string, uint8_t> kConditions = {
    {"always", 0}, {"eq", 1}, {"ge", 2}, {"gt", 3},
    {"ne", 5}, {"lt", 6}, {"le", 7}};
const std::unordered_map<std::string, uint8_t> kSpecialCtl = {
    {"loop", 0}, {"once", 1}};
const std::unordered_map<std::string, uint8_t> kInputMode = {
    {"normal", 0}, {"broad", 2}};
const std::unordered_map<std::string, uint8_t> kIoType = {
    {"fp16", 0}, {"u8", 2}, {"s8", 3}};
const std::unordered_map<std::string, uint8_t> kPostKind = {
    {"pool", 0}, {"pick", 1}, {"soft", 2}};
const std::unordered_map<std::string, uint8_t> kPostRow = {
    {"r1", 0}, {"r2", 1}, {"r3", 2}, {"r4", 3}};
const std::unordered_map<std::string, uint8_t> kPostCol = {
    {"c1", 0}, {"c2", 1}, {"c3", 2}, {"c4", 3}};
const std::unordered_map<std::string, uint8_t> kPostCtl = {
    {"next", 0}, {"last", 1}, {"first", 2}, {"init", 3}};
const std::unordered_map<std::string, uint8_t> kPostAct = {
    {"none", 0}, {"rect", 1}, {"sig", 2}, {"tanh", 3}};
const std::unordered_map<std::string, uint8_t> kFilterData = {
    {"wt3", 0}, {"wt9", 2}, {"in6", 4}, {"in9x2", 6}, {"in9", 7}};
const std::unordered_map<std::string, uint8_t> kFilterKind = {
    {"inactive", 0}, {"x1", 1}, {"x2", 2}, {"x4", 3}};
const std::unordered_map<std::string, uint8_t> kFilterMode = {
    {"global", 0}, {"slice", 1}};
const std::unordered_map<std::string, uint8_t> kFilterSum = {
    {"direct", 0}, {"partial", 1}};

const std::unordered_map<std::string, uint32_t> kInitialRegisters = {
    {"$g0", 0}, {"$g1", 1}, {"$g2", 2}, {"$g3", 3}, {"$g4", 4},
    {"$g5", 5}, {"$g6", 6}, {"$g7", 7}, {"$g8", 8}, {"$g9", 9},
    {"$g10", 10}, {"$g11", 11}, {"$g12", 12}, {"$g13", 13},
    {"$g14", 14}, {"$g15", 15}, {"$s0", 16}, {"$s1", 17},
    {"$s2", 18}, {"$s3", 19}, {"$s4", 20}, {"$s5", 21},
    {"$s6", 22}, {"$s7", 23}, {"$s8", 24}, {"$s9", 25},
    {"$s10", 26}, {"$s11", 27}, {"$s12", 28}, {"$s13", 29},
    {"$s14", 30}, {"$s15", 31}, {"$ctl", 48}, {"$next", 52},
    {"$qos", 56}, {"$err", 60}};

struct Label {
  uint32_t address = 0;
  std::string name;
  std::string engine;
  std::string section;
  unsigned line = 0;
};

struct Relocation {
  uint64_t offset = 0;
  std::string target;
  bool fullWidth = false;
  unsigned line = 0;
};

struct ParseSection {
  std::string engine;
  std::string section;
  uint64_t cursor = 0;
  std::vector<uint8_t> bytes;
  std::vector<Relocation> relocations;
  std::optional<uint64_t> firstElement;
  std::unordered_map<std::string, std::unique_ptr<Label>> labels;
  std::vector<const Label *> labelOrder;
};

struct EngineState {
  ParseSection text;
  ParseSection data;
  std::unordered_map<std::string, std::string> localDefs;
  std::vector<std::unique_ptr<Label>> labelStorage;
  std::vector<const Label *> labelOrder;
  std::unordered_map<std::string, const Label *> labelLookup;
};

struct ExpectState {
  ParseSection data;
};

struct TokenizedLine {
  std::vector<std::string> labels;
  std::string command;
  std::vector<std::string> args;
};

class Impl {
public:
  explicit Impl(std::string path) : path_(std::move(path)) {
    for (size_t i = 0; i < engines_.size(); ++i) {
      engines_[i].text.engine = std::string(kEngineNames[i]);
      engines_[i].text.section = ".text";
      engines_[i].data.engine = std::string(kEngineNames[i]);
      engines_[i].data.section = ".data";
    }
    memory_.engine = ".memory";
    memory_.section = ".data";
    activeEngine_ = 0;
    activeSection_ = &engines_[0].text;
    localDefs_ = &engines_[0].localDefs;
  }

  Program run();

private:
  [[noreturn]] void fail(unsigned line, const std::string &message) const {
    std::ostringstream text;
    text << message;
    if (line && !currentRawLine_.empty())
      text << " [line " << line << "]: '" << currentRawLine_ << "'";
    throw AssemblerError(path_, line, text.str());
  }

  static std::string trim(std::string_view value) {
    size_t begin = 0;
    while (begin < value.size() &&
           std::isspace(static_cast<unsigned char>(value[begin])))
      ++begin;
    size_t end = value.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(value[end - 1])))
      --end;
    return std::string(value.substr(begin, end - begin));
  }

  static std::vector<std::string> splitComma(std::string_view value) {
    std::vector<std::string> result;
    size_t start = 0;
    while (true) {
      size_t comma = value.find(',', start);
      result.push_back(trim(value.substr(
          start, comma == std::string_view::npos ? value.size() - start
                                                  : comma - start)));
      if (comma == std::string_view::npos)
        break;
      start = comma + 1;
    }
    if (result.size() == 1 && result.front().empty())
      result.clear();
    return result;
  }

  static bool validLabel(const std::string &value) {
    if (value.size() < 3 || (value[0] != 'L' && value[0] != 'G') ||
        value[1] != '.')
      return false;
    for (size_t i = 2; i < value.size(); ++i) {
      unsigned char c = static_cast<unsigned char>(value[i]);
      if (!std::isalnum(c) && c != '_')
        return false;
    }
    return true;
  }

  static bool isInteger(const std::string &value, bool allowSigned) {
    if (value.empty())
      return false;
    size_t pos = 0;
    if (allowSigned && (value[0] == '+' || value[0] == '-'))
      pos = 1;
    if (pos == value.size())
      return false;
    if (value.size() >= pos + 2 && value[pos] == '0' &&
        (value[pos + 1] == 'x' || value[pos + 1] == 'X')) {
      if (pos + 2 == value.size())
        return false;
      for (size_t i = pos + 2; i < value.size(); ++i)
        if (!std::isxdigit(static_cast<unsigned char>(value[i])))
          return false;
      return true;
    }
    for (size_t i = pos; i < value.size(); ++i)
      if (!std::isdigit(static_cast<unsigned char>(value[i])))
        return false;
    return true;
  }

  static int64_t parseInteger(const std::string &value) {
    int base = 10;
    size_t pos = (!value.empty() && (value[0] == '+' || value[0] == '-')) ? 1 : 0;
    if (value.size() >= pos + 2 && value[pos] == '0' &&
        (value[pos + 1] == 'x' || value[pos + 1] == 'X'))
      base = 16;
    char *end = nullptr;
    errno = 0;
    long long parsed = std::strtoll(value.c_str(), &end, base);
    if (errno || !end || *end)
      throw std::runtime_error("invalid integer '" + value + "'");
    return parsed;
  }

  static uint32_t parseUnsigned(const std::string &value) {
    return static_cast<uint32_t>(parseInteger(value));
  }

  std::string expandToken(const std::string &token) const {
    if (localDefs_) {
      auto local = localDefs_->find(token);
      if (local != localDefs_->end())
        return local->second;
    }
    auto global = globalDefs_.find(token);
    return global == globalDefs_.end() ? token : global->second;
  }

  std::string nextLabel(std::string_view line, size_t &cursor) const {
    while (cursor < line.size() &&
           std::isspace(static_cast<unsigned char>(line[cursor])))
      ++cursor;
    size_t colon = line.find(':', cursor);
    if (colon == std::string_view::npos)
      return {};
    std::string candidate = trim(line.substr(cursor, colon - cursor));
    if (!validLabel(candidate))
      return {};
    cursor = colon + 1;
    return candidate;
  }

  TokenizedLine tokenize(std::string raw) const {
    size_t comment = raw.find('#');
    if (comment != std::string::npos)
      raw.erase(comment);
    std::string_view line(raw);
    size_t cursor = 0;
    TokenizedLine result;
    while (result.labels.size() < 4) {
      std::string label = nextLabel(line, cursor);
      if (label.empty())
        break;
      result.labels.push_back(std::move(label));
    }
    std::string rest = trim(line.substr(std::min(cursor, line.size())));
    if (rest.empty())
      return result;
    size_t split = 0;
    while (split < rest.size() &&
           !std::isspace(static_cast<unsigned char>(rest[split])) &&
           rest[split] != ',')
      ++split;
    result.command = rest.substr(0, split);
    size_t begin = split;
    while (begin < rest.size() &&
           (std::isspace(static_cast<unsigned char>(rest[begin])) ||
            rest[begin] == ','))
      ++begin;
    if (begin < rest.size())
      result.args = splitComma(std::string_view(rest).substr(begin));
    for (std::string &arg : result.args)
      arg = expandToken(arg);
    return result;
  }

  void defineLabel(const std::string &name) {
    uint32_t address = static_cast<uint32_t>(activeSection_->cursor);
    if (activeEngine_)
      address >>= 2;
    auto label = std::make_unique<Label>();
    label->address = address;
    label->name = name;
    label->engine = activeSection_->engine;
    label->section = activeSection_->section;
    label->line = currentLine_;

    if (name[0] == 'G') {
      if (globalLabels_.count(name))
        fail(currentLine_, "duplicate global label");
      Label *raw = label.get();
      globalLabelOrder_.push_back(raw);
      globalLabels_.emplace(name, std::move(label));
      return;
    }

    if (activeEngine_) {
      size_t engine = *activeEngine_;
      if (engineLabelLookup_[engine].count(name))
        fail(currentLine_, "duplicate label");
      Label *raw = label.get();
      engineLabelStorage_[engine].push_back(std::move(label));
      engineLabelLookup_[engine].emplace(name, raw);
      engineLabelOrder_[engine].push_back(raw);
    } else {
      if (activeSection_->labels.count(name))
        fail(currentLine_, "duplicate label");
      Label *raw = label.get();
      activeSection_->labels.emplace(name, std::move(label));
      activeSection_->labelOrder.push_back(raw);
    }
  }
  void requireArgs(const TokenizedLine &line, size_t low, size_t high) const {
    if (line.args.size() < low)
      fail(currentLine_, "too few arguments for '" + line.command + "'");
    if (line.args.size() > high)
      fail(currentLine_, "too many arguments for '" + line.command + "'");
    for (const std::string &arg : line.args)
      if (arg.empty())
        fail(currentLine_, "empty argument for '" + line.command + "'");
  }

  void writeAt(uint64_t position, uint32_t value, size_t width,
               bool element = true) {
    if (element &&
        (!activeSection_->firstElement || position < *activeSection_->firstElement))
      activeSection_->firstElement = position;
    if (position > std::numeric_limits<size_t>::max() - width)
      fail(currentLine_, "section address overflow");
    size_t end = static_cast<size_t>(position) + width;
    if (activeSection_->bytes.size() < end)
      activeSection_->bytes.resize(end, 0);
    for (size_t i = 0; i < width; ++i)
      activeSection_->bytes[static_cast<size_t>(position) + i] =
          static_cast<uint8_t>((value >> (8 * i)) & 0xff);
  }

  void emitWord(uint32_t value) {
    uint64_t pos = activeSection_->cursor;
    if (pos & 3)
      pos += 4 - (pos & 3);
    writeAt(pos, value, 4);
    activeSection_->cursor = pos + 4;
  }

  void emitHalf(uint32_t value) {
    uint64_t pos = activeSection_->cursor;
    if (pos & 1)
      ++pos;
    writeAt(pos, value, 2);
    activeSection_->cursor = pos + 2;
  }

  void emitByte(uint32_t value) {
    writeAt(activeSection_->cursor, value, 1);
    ++activeSection_->cursor;
  }

  void emitLabelWord(const std::string &target) {
    uint64_t pos = activeSection_->cursor;
    if (pos & 3)
      pos += 4 - (pos & 3);
    if (!activeSection_->firstElement || pos < *activeSection_->firstElement)
      activeSection_->firstElement = pos;
    activeSection_->firstElement = pos;
    if (activeSection_->bytes.size() < pos + 4)
      activeSection_->bytes.resize(static_cast<size_t>(pos) + 4, 0);
    activeSection_->relocations.push_back(
        Relocation{pos, target, true, currentLine_});
    activeSection_->cursor = pos + 4;
  }


  uint8_t reg(const std::string &name) const {
    auto found = kRegisters.find(name);
    if (found == kRegisters.end())
      fail(currentLine_, "bad register '" + name + "'");
    return found->second;
  }

  uint8_t condition(const std::string &name) const {
    auto found = kConditions.find(name);
    if (found == kConditions.end())
      fail(currentLine_, "bad condition '" + name + "'");
    return found->second;
  }

  uint16_t opcode(const std::string &name) const {
    auto found = kOpcodes.find(name);
    if (found == kOpcodes.end())
      fail(currentLine_, "unknown command '" + name + "'");
    return found->second;
  }

  uint32_t immediate(const std::string &text, int64_t low, int64_t high) {
    if (!isInteger(text, true))
      fail(currentLine_, "bad immediate '" + text + "'");
    int64_t value = parseInteger(text);
    if (value < low || value >= high)
      fail(currentLine_, "immediate out-of-range '" + text + "'");
    return static_cast<uint32_t>(value) & 0xffffu;
  }

  uint32_t parseHalfFloat(const std::string &text) {
    if (text == "Inf" || text == "+Inf")
      return 0x7c00;
    if (text == "-Inf")
      return 0xfc00;
    char *end = nullptr;
    errno = 0;
    double value = std::strtod(text.c_str(), &end);
    if (errno || !end || *end)
      fail(currentLine_, "bad fp value '" + text + "'");
    uint32_t sign = std::signbit(value) ? 0x8000u : 0;
    double magnitude = std::fabs(value);
    if (magnitude == 0)
      return sign;
    int exponent = 0;
    double fraction = std::frexp(magnitude, &exponent);
    int unbiased = exponent - 1;
    if (unbiased < -14)
      fail(currentLine_, "fp value too small '" + text + "'");
    if (unbiased > 15)
      fail(currentLine_, "fp value too big '" + text + "'");
    uint32_t mantissa =
        static_cast<uint32_t>(std::ldexp(fraction, 1) * 1024.0) & 0x3ffu;
    return sign | (static_cast<uint32_t>(unbiased + 15) << 10) | mantissa;
  }

  void emitExpectAddress(const std::string &text) {
    uint64_t pos = activeSection_->cursor;
    if (pos & 3)
      pos += 4 - (pos & 3);
    if (isLabelRef(text)) {
      activeSection_->firstElement = pos;
    if (activeSection_->bytes.size() < pos + 4)
        activeSection_->bytes.resize(static_cast<size_t>(pos) + 4, 0);
      activeSection_->relocations.push_back(
          Relocation{pos, text, true, currentLine_});
    } else {
      writeAt(pos, parseUnsigned(text), 4);
    }
    activeSection_->cursor = pos + 4;
  }

  static bool isLabelRef(const std::string &text) { return validLabel(text); }

  void parseDirective(const TokenizedLine &line) {
    const std::string &cmd = line.command;
    if (cmd == ".engine") {
      requireArgs(line, 1, 1);
      auto found = std::find(kEngineNames.begin(), kEngineNames.end(),
                             line.args[0]);
      if (found == kEngineNames.end())
        fail(currentLine_, "invalid engine '" + line.args[0] + "'");
      activeEngine_ = std::distance(kEngineNames.begin(), found);
      localDefs_ = &engines_[*activeEngine_].localDefs;
      activeSection_ = &engines_[*activeEngine_].text;
      return;
    }
    if (cmd == ".memory") {
      requireArgs(line, 0, 0);
      activeEngine_.reset();
      localDefs_ = nullptr;
      activeSection_ = &memory_;
      return;
    }
    if (cmd == ".expect") {
      requireArgs(line, 1, 1);
      activeEngine_.reset();
      localDefs_ = nullptr;
      expects_.emplace_back();
      activeSection_ = &expects_.back().data;
      activeSection_->engine = ".expect";
      activeSection_->section = ".data";
      emitExpectAddress(line.args[0]);
      return;
    }
    if (cmd == ".extern") {
      requireArgs(line, 1, std::numeric_limits<size_t>::max());
      for (const std::string &arg : line.args)
        if (!isLabelRef(arg))
          fail(currentLine_, ".extern argument is not a label: '" + arg + "'");
      return;
    }
    if (cmd == ".text" || cmd == ".data") {
      requireArgs(line, 0, 0);
      if (!activeEngine_)
        fail(currentLine_, "no engine is active");
      activeSection_ = cmd == ".text" ? &engines_[*activeEngine_].text
                                       : &engines_[*activeEngine_].data;
      return;
    }
    if (cmd == ".=") {
      requireArgs(line, 1, 1);
      activeSection_->cursor = parseUnsigned(line.args[0]);
      return;
    }
    if (cmd == ".balign") {
      requireArgs(line, 1, 1);
      uint32_t alignment = parseUnsigned(line.args[0]);
      if (!alignment)
        fail(currentLine_, "alignment must be non-zero");
      uint64_t remainder = activeSection_->cursor % alignment;
      if (remainder)
        activeSection_->cursor += alignment - remainder;
      return;
    }
    if (cmd == ".symalias") {
      requireArgs(line, 2, 2);
      if (!isLabelRef(line.args[0]) || !isLabelRef(line.args[1]))
        fail(currentLine_, ".symalias arguments must be labels");
      if (line.args[0] == line.args[1])
        fail(currentLine_, "symbol alias must target a different label");
      if (symbolAliases_.count(line.args[0]))
        fail(currentLine_, "duplicate symbol alias '" + line.args[0] + "'");
      symbolAliases_[line.args[0]] = line.args[1];
      return;
    }
    if (cmd == ".def" || cmd == ".ldef") {
      requireArgs(line, 2, 2);
      unsigned char first = static_cast<unsigned char>(line.args[0][0]);
      if (!std::isalpha(first) && first != '_')
        fail(currentLine_, "bad define token");
      if (cmd == ".ldef") {
        if (!localDefs_)
          fail(currentLine_, "no engine is active for .ldef");
        if (localDefs_->count(line.args[0]))
          fail(currentLine_, "duplicate define");
        (*localDefs_)[line.args[0]] = line.args[1];
      } else {
        if (globalDefs_.count(line.args[0]))
          fail(currentLine_, "duplicate global define");
        globalDefs_[line.args[0]] = line.args[1];
      }
      return;
    }
    if (cmd == ".byte") {
      requireArgs(line, 1, std::numeric_limits<size_t>::max());
      for (const std::string &arg : line.args)
        emitByte(parseUnsigned(arg));
      return;
    }
    if (cmd == ".hword") {
      requireArgs(line, 1, std::numeric_limits<size_t>::max());
      for (const std::string &arg : line.args) {
        if (isLabelRef(arg))
          fail(currentLine_, ".hword does not support label relocation");
        emitHalf(parseUnsigned(arg));
      }
      return;
    }
    if (cmd == ".word") {
      requireArgs(line, 1, std::numeric_limits<size_t>::max());
      for (const std::string &arg : line.args) {
        if (isLabelRef(arg))
          emitLabelWord(arg);
        else
          emitWord(parseUnsigned(arg));
      }
      return;
    }
    if (cmd == ".fill") {
      requireArgs(line, 2, 2);
      uint32_t count = parseUnsigned(line.args[0]);
      uint32_t value = parseUnsigned(line.args[1]);
      for (uint32_t i = 0; i < count; ++i)
        emitWord(value);
      return;
    }
    if (cmd == ".hfloat") {
      requireArgs(line, 1, std::numeric_limits<size_t>::max());
      for (const std::string &arg : line.args)
        emitHalf(parseHalfFloat(arg));
      return;
    }
    if (cmd == ".initial") {
      requireArgs(line, 2, 2);
      auto found = kInitialRegisters.find(line.args[0]);
      if (found == kInitialRegisters.end())
        fail(currentLine_, "invalid device register '" + line.args[0] + "'");
      initials_[found->second] = parseUnsigned(line.args[1]);
      hasInitials_ = true;
      return;
    }
    fail(currentLine_, "unknown directive '" + cmd + "'");
  }
  bool inEngine(std::string_view name) const {
    return activeEngine_ && kEngineNames[*activeEngine_] == name;
  }

  uint64_t emitInstruction(uint32_t value) {
    uint64_t pos = activeSection_->cursor;
    if (pos & 3)
      pos += 4 - (pos & 3);
    writeAt(pos, value, 4);
    activeSection_->cursor = pos + 4;
    return pos;
  }

  uint32_t parseInputImmediate(const TokenizedLine &line) {
    requireArgs(line, 0, 4);
    std::optional<uint8_t> ctl, ioType, mode;
    std::optional<uint32_t> size;
    for (const std::string &arg : line.args) {
      if (kSpecialCtl.count(arg)) {
        if (ctl)
          fail(currentLine_, "field ctl: duplicate value '" + arg + "'");
        ctl = kSpecialCtl.at(arg);
      } else if (kIoType.count(arg)) {
        if (ioType)
          fail(currentLine_, "field io_type: duplicate value '" + arg + "'");
        ioType = kIoType.at(arg);
      } else if (kInputMode.count(arg)) {
        if (mode)
          fail(currentLine_, "field input_mode: duplicate value '" + arg + "'");
        mode = kInputMode.at(arg);
      } else if (isInteger(arg, false)) {
        if (size)
          fail(currentLine_, "field input_size: duplicate value '" + arg + "'");
        int64_t value = parseInteger(arg);
        if (value < 0 || value >= 16)
          fail(currentLine_, "field input_size: value out of range '" + arg + "'");
        size = static_cast<uint32_t>(value);
      } else {
        fail(currentLine_, "unrecognized argument '" + arg + "'");
      }
    }
    return ((ctl.value_or(0) & 1u) << 25) |
           (static_cast<uint32_t>(ioType.value_or(0)) << 9) |
           (static_cast<uint32_t>(mode.value_or(0)) << 7) | size.value_or(0);
  }

  uint32_t parseFilterImmediate(const TokenizedLine &line) {
    requireArgs(line, 2, 6);
    std::optional<uint8_t> ctl, sum, mode, kind, data;
    std::optional<uint32_t> mask;
    for (const std::string &arg : line.args) {
      if (kSpecialCtl.count(arg)) {
        if (ctl)
          fail(currentLine_, "field ctl: duplicate value '" + arg + "'");
        ctl = kSpecialCtl.at(arg);
      } else if (kFilterSum.count(arg)) {
        if (sum)
          fail(currentLine_, "field filter_sum: duplicate value '" + arg + "'");
        sum = kFilterSum.at(arg);
      } else if (kFilterMode.count(arg)) {
        if (mode)
          fail(currentLine_, "field filter_mode: duplicate value '" + arg + "'");
        mode = kFilterMode.at(arg);
      } else if (kFilterKind.count(arg)) {
        if (kind)
          fail(currentLine_, "field filter_kind: duplicate value '" + arg + "'");
        kind = kFilterKind.at(arg);
      } else if (kFilterData.count(arg)) {
        if (data)
          fail(currentLine_, "field filter_data: duplicate value '" + arg + "'");
        data = kFilterData.at(arg);
      } else if (isInteger(arg, false)) {
        if (mask)
          fail(currentLine_, "field filter_mask: duplicate value '" + arg + "'");
        int64_t value = parseInteger(arg);
        if (value < 0 || value >= 512)
          fail(currentLine_, "field filter_mask: value out of range '" + arg + "'");
        mask = static_cast<uint32_t>(value);
      } else {
        fail(currentLine_, "unrecognized argument '" + arg + "'");
      }
    }
    if (!kind)
      fail(currentLine_, "field filter_kind: not defined");
    if (!data)
      fail(currentLine_, "field filter_data: not defined");
    return ((ctl.value_or(0) & 1u) << 25) |
           (mask.value_or(0) << 7) |
           (static_cast<uint32_t>(sum.value_or(0)) << 6) |
           (static_cast<uint32_t>(mode.value_or(0)) << 5) |
           (static_cast<uint32_t>(*kind) << 3) | static_cast<uint32_t>(*data);
  }

  uint32_t parsePostImmediate(const TokenizedLine &line) {
    requireArgs(line, 0, 6);
    std::optional<uint8_t> ctl, postCtl, row, col, kind, act;
    for (const std::string &arg : line.args) {
      if (kSpecialCtl.count(arg)) {
        if (ctl)
          fail(currentLine_, "field ctl: duplicate value '" + arg + "'");
        ctl = kSpecialCtl.at(arg);
      } else if (kPostCtl.count(arg)) {
        if (postCtl)
          fail(currentLine_, "field post_ctl: duplicate value '" + arg + "'");
        postCtl = kPostCtl.at(arg);
      } else if (kPostRow.count(arg)) {
        if (row)
          fail(currentLine_, "field post_row: duplicate value '" + arg + "'");
        row = kPostRow.at(arg);
      } else if (kPostCol.count(arg)) {
        if (col)
          fail(currentLine_, "field post_col: duplicate value '" + arg + "'");
        col = kPostCol.at(arg);
      } else if (kPostKind.count(arg)) {
        if (kind)
          fail(currentLine_, "field post_kind: duplicate value '" + arg + "'");
        kind = kPostKind.at(arg);
      } else if (kPostAct.count(arg)) {
        if (act)
          fail(currentLine_, "field post_act: duplicate value '" + arg + "'");
        act = kPostAct.at(arg);
      } else {
        fail(currentLine_, "unrecognized argument '" + arg + "'");
      }
    }
    return ((ctl.value_or(0) & 1u) << 25) |
           (static_cast<uint32_t>(postCtl.value_or(0)) << 8) |
           (static_cast<uint32_t>(row.value_or(0)) << 6) |
           (static_cast<uint32_t>(col.value_or(0)) << 4) |
           (static_cast<uint32_t>(kind.value_or(0)) << 2) |
           static_cast<uint32_t>(act.value_or(0));
  }

  uint32_t parseOutputImmediate(const TokenizedLine &line) {
    requireArgs(line, 0, 2);
    std::optional<uint8_t> ctl, ioType;
    for (const std::string &arg : line.args) {
      if (kSpecialCtl.count(arg)) {
        if (ctl)
          fail(currentLine_, "field ctl: duplicate value '" + arg + "'");
        ctl = kSpecialCtl.at(arg);
      } else if (kIoType.count(arg)) {
        if (ioType)
          fail(currentLine_, "field io_type: duplicate value '" + arg + "'");
        ioType = kIoType.at(arg);
      } else {
        fail(currentLine_, "unrecognized argument '" + arg + "'");
      }
    }
    return ((ctl.value_or(0) & 1u) << 25) |
           (static_cast<uint32_t>(ioType.value_or(0)) << 9);
  }
  void parseInstruction(const TokenizedLine &line) {
    const std::string &cmd = line.command;
    uint32_t op = opcode(cmd);

    if (cmd == "wait") {
      requireArgs(line, 2, 2);
      uint8_t cc = condition(line.args[0]);
      uint8_t target = reg(line.args[1]);
      if (target < 16)
        fail(currentLine_, "wait on local register");
      emitInstruction((op << 26) | (cc << 21) | (target << 16));
      return;
    }
    if (cmd == "j" || cmd == "ja") {
      requireArgs(line, 1, 3);
      std::string cc = "always";
      std::string base = "$r0";
      std::string target;
      if (line.args.size() == 1) {
        target = line.args[0];
      } else if (line.args.size() == 3) {
        cc = line.args[0];
        base = line.args[1];
        target = line.args[2];
      } else {
        fail(currentLine_, "bad argument count for '" + cmd + "'");
      }
      uint32_t instruction = (op << 26) | (condition(cc) << 21) |
                             (reg(base) << 16);
      if (cmd == "j") {
        emitInstruction(instruction | (reg(target) << 11));
      } else if (isLabelRef(target)) {
        uint64_t pos = emitInstruction(instruction);
        activeSection_->relocations.push_back(
            Relocation{pos, target, false, currentLine_});
      } else {
        emitInstruction(instruction | immediate(target, 0, 1 << 14));
      }
      return;
    }
    if (cmd == "call") {
      requireArgs(line, 2, 2);
      emitInstruction((op << 26) | (reg(line.args[0]) << 21) |
                      (reg(line.args[1]) << 11));
      return;
    }
    if (cmd == "calla") {
      requireArgs(line, 2, 2);
      uint32_t instruction = (op << 26) | (reg(line.args[0]) << 21);
      if (isLabelRef(line.args[1])) {
        uint64_t pos = emitInstruction(instruction);
        activeSection_->relocations.push_back(
            Relocation{pos, line.args[1], false, currentLine_});
      } else {
        emitInstruction(instruction | immediate(line.args[1], 0, 1 << 14));
      }
      return;
    }
    if (cmd == "lda" || cmd == "sta") {
      requireArgs(line, 2, 2);
      uint8_t r = reg(line.args[0]);
      uint32_t instruction =
          (op << 26) | ((cmd == "lda" ? r : 0) << 21) |
          ((cmd == "lda" ? 0 : r) << 16);
      if (isLabelRef(line.args[1])) {
        uint64_t pos = emitInstruction(instruction);
        activeSection_->relocations.push_back(
            Relocation{pos, line.args[1], false, currentLine_});
      } else {
        emitInstruction(instruction | immediate(line.args[1], 0, 1 << 14));
      }
      return;
    }
    if (cmd == "ld" || cmd == "ldu" || cmd == "st" || cmd == "stu") {
      bool load = cmd == "ld" || cmd == "ldu";
      bool update = cmd == "ldu" || cmd == "stu";
      requireArgs(line, update ? 3 : 2, 3);
      uint8_t valueReg = reg(line.args[0]);
      uint8_t baseReg = reg(line.args[1]);
      if (update && baseReg >= 16)
        fail(currentLine_, "update base must be local");
      if (cmd == "ldu" && line.args[0] == line.args[1])
        fail(currentLine_, "common target and base registers");
      uint32_t offset = 0;
      if (line.args.size() == 3)
        offset = immediate(line.args[2], -1024, 1024);
      uint8_t target = load ? valueReg : 0;
      uint8_t source = load ? 0 : valueReg;
      emitInstruction((op << 26) | (target << 21) | (source << 16) |
                      (baseReg << 11) | (offset & 0x7ff));
      return;
    }
    if (cmd == "input" || cmd == "filter" || cmd == "post" || cmd == "output") {
      requireArgs(line, 1, 2);
      if (!inEngine(cmd))
        fail(currentLine_, "bad op in engine");
      std::string ctl = "loop";
      std::string target = line.args[0];
      if (line.args.size() == 2) {
        ctl = line.args[0];
        target = line.args[1];
      }
      if (!kSpecialCtl.count(ctl))
        fail(currentLine_, "bad special control '" + ctl + "'");
      emitInstruction((op << 26) | (kSpecialCtl.at(ctl) << 25) |
                      (reg(target) << 11));
      return;
    }
    if (cmd == "inputi") {
      if (!inEngine("input"))
        fail(currentLine_, "input op outside input engine");
      emitInstruction((op << 26) | parseInputImmediate(line));
      return;
    }
    if (cmd == "filteri") {
      emitInstruction((op << 26) | parseFilterImmediate(line));
      return;
    }
    if (cmd == "posti") {
      if (!inEngine("post"))
        fail(currentLine_, "post op outside post engine");
      emitInstruction((op << 26) | parsePostImmediate(line));
      return;
    }
    if (cmd == "outputi") {
      if (!inEngine("output"))
        fail(currentLine_, "output op outside output engine");
      emitInstruction((op << 26) | parseOutputImmediate(line));
      return;
    }
    if (cmd == "copy" || cmd == "copyu") {
      requireArgs(line, 2, 2);
      emitInstruction((op << 26) | (reg(line.args[0]) << 21) |
                      (reg(line.args[1]) << 11));
      return;
    }
    if (cmd == "copyi" || cmd == "copyui") {
      requireArgs(line, 2, 2);
      uint32_t instruction = (op << 26) | (reg(line.args[0]) << 21);
      if (isLabelRef(line.args[1])) {
        uint64_t pos = emitInstruction(instruction);
        activeSection_->relocations.push_back(
            Relocation{pos, line.args[1], false, currentLine_});
      } else {
        emitInstruction(instruction | immediate(line.args[1], 0, 1 << 16));
      }
      return;
    }
    if (cmd == "add" || cmd == "sub" || cmd == "and" || cmd == "or" ||
        cmd == "xor" || cmd == "cand" || cmd == "shl" || cmd == "shr" ||
        cmd == "shra" || cmd == "mul") {
      requireArgs(line, 3, 3);
      emitInstruction((op << 26) | (reg(line.args[0]) << 21) |
                      (reg(line.args[1]) << 16) |
                      (reg(line.args[2]) << 11));
      return;
    }
    if (cmd == "addi" || cmd == "subi" || cmd == "andi" || cmd == "ori" ||
        cmd == "xori" || cmd == "candi" || cmd == "shli" || cmd == "shri" ||
        cmd == "shrai" || cmd == "muli") {
      requireArgs(line, 3, 3);
      emitInstruction((op << 26) | (reg(line.args[0]) << 21) |
                      (reg(line.args[1]) << 16) |
                      immediate(line.args[2], 0, 1 << 16));
      return;
    }
    fail(currentLine_, "unknown command '" + cmd + "'");
  }

  void parseLine(const std::string &raw) {
    TokenizedLine line = tokenize(raw);
    for (const std::string &label : line.labels)
      defineLabel(label);
    if (line.command.empty())
      return;
    if (line.command[0] == '.')
      parseDirective(line);
    else
      parseInstruction(line);
  }
  const Label *findLabel(const ParseSection &section,
                         const std::string &name) const {
    std::unordered_set<std::string> visited;
    return findLabel(section, name, visited);
  }

  const Label *findLabel(const ParseSection &section, const std::string &name,
                         std::unordered_set<std::string> &visited) const {
    if (!visited.insert(name).second)
      return nullptr;
    auto local = section.labels.find(name);
    if (local != section.labels.end())
      return local->second.get();
    if (section.engine != ".memory" && section.engine != ".expect") {
      auto engine = std::find(kEngineNames.begin(), kEngineNames.end(),
                              section.engine);
      size_t index = static_cast<size_t>(
          std::distance(kEngineNames.begin(), engine));
      auto found = engineLabelLookup_[index].find(name);
      if (found != engineLabelLookup_[index].end())
        return found->second;
    }
    auto global = globalLabels_.find(name);
    if (global != globalLabels_.end())
      return global->second.get();
    auto alias = symbolAliases_.find(name);
    if (alias != symbolAliases_.end())
      return findLabel(section, alias->second, visited);
    return nullptr;
  }

  void patchBytes(const ParseSection &original, std::vector<uint8_t> &bytes) {
    for (const Relocation &relocation : original.relocations) {
      const Label *label = findLabel(original, relocation.target);
      if (!label)
        fail(relocation.line,
             "could not find label '" + relocation.target + "'");
      size_t width = relocation.fullWidth ? 4 : 2;
      if (relocation.offset + width > bytes.size())
        fail(relocation.line, "relocation offset outside section");
      uint32_t value =
          relocation.fullWidth ? label->address : (label->address & 0xffffu);
      for (size_t i = 0; i < width; ++i)
        bytes[static_cast<size_t>(relocation.offset) + i] =
            static_cast<uint8_t>((value >> (8 * i)) & 0xff);
    }
  }

  std::vector<Symbol> symbolsFor(const ParseSection &section) const {
    if (section.engine == ".expect")
      return {};
    std::vector<const Label *> labels;
    if (section.engine == ".memory") {
      labels = section.labelOrder;
    } else {
      auto engine = std::find(kEngineNames.begin(), kEngineNames.end(),
                              section.engine);
      size_t index = static_cast<size_t>(
          std::distance(kEngineNames.begin(), engine));
      for (const Label *label : engineLabelOrder_[index])
        if (label->section == section.section)
          labels.push_back(label);
    }
    for (const Label *label : globalLabelOrder_)
      if (label->engine == section.engine && label->section == section.section)
        labels.push_back(label);
    std::stable_sort(labels.begin(), labels.end(),
                     [](const Label *left, const Label *right) {
                       return left->address < right->address;
                     });
    std::vector<Symbol> symbols;
    symbols.reserve(labels.size());
    for (const Label *label : labels)
      symbols.push_back(Symbol{label->address, label->name});
    return symbols;
  }

  OutputSection makeSection(const ParseSection &section, uint16_t engine,
                            uint16_t sectionId, uint64_t firstPosition,
                            uint32_t startAddress, bool withSymbols = true) {
    std::vector<uint8_t> bytes = section.bytes;
    patchBytes(section, bytes);
    if (firstPosition > bytes.size())
      fail(0, "internal error: section first position outside data");
    OutputSection output;
    output.engine = engine;
    output.section = sectionId;
    output.startAddress = startAddress;
    output.contents.assign(bytes.begin() + static_cast<size_t>(firstPosition),
                           bytes.end());
    if (withSymbols)
      output.symbols = symbolsFor(section);
    return output;
  }

  Program finish() {
    Program program;
    for (size_t i = 0; i < engines_.size(); ++i) {
      if (engines_[i].text.firstElement)
        program.sections.push_back(makeSection(
            engines_[i].text, static_cast<uint16_t>(i), 1, 0, kTextBase[i]));
      if (engines_[i].data.firstElement)
        program.sections.push_back(makeSection(
            engines_[i].data, static_cast<uint16_t>(i), 2, 0, kDataBase[i]));
    }
    if (hasInitials_) {
      std::array<uint32_t, 64> values{};
      for (const auto &entry : initials_)
        values[entry.first] = entry.second;
      if (!initials_.count(48))
        values[48] = 0x0f1;
      OutputSection initial;
      initial.engine = 0xfffd;
      initial.startAddress = 0x20000;
      initial.contents.resize(256);
      for (size_t i = 0; i < values.size(); ++i)
        for (size_t byte = 0; byte < 4; ++byte)
          initial.contents[i * 4 + byte] =
              static_cast<uint8_t>((values[i] >> (8 * byte)) & 0xff);
      program.sections.push_back(std::move(initial));
    }
    if (memory_.firstElement)
      program.sections.push_back(makeSection(memory_, 0xffff, 0, *memory_.firstElement,
                                             static_cast<uint32_t>(*memory_.firstElement)));
    for (ExpectState &expect : expects_) {
      if (!expect.data.firstElement)
        continue;
      std::vector<uint8_t> bytes = expect.data.bytes;
      patchBytes(expect.data, bytes);
      if (bytes.size() < 4)
        fail(0, "invalid expect section");
      uint32_t address = static_cast<uint32_t>(bytes[0]) |
                         (static_cast<uint32_t>(bytes[1]) << 8) |
                         (static_cast<uint32_t>(bytes[2]) << 16) |
                         (static_cast<uint32_t>(bytes[3]) << 24);
      OutputSection section;
      section.engine = 0xfffe;
      section.startAddress = address;
      section.contents.assign(bytes.begin() + 4, bytes.end());
      program.sections.push_back(std::move(section));
    }
    return program;
  }

  std::string path_;
  unsigned currentLine_ = 0;
  std::string currentRawLine_;
  std::array<EngineState, 4> engines_;
  ParseSection memory_;
  std::vector<ExpectState> expects_;
  std::optional<size_t> activeEngine_;
  ParseSection *activeSection_ = nullptr;
  std::unordered_map<std::string, std::unique_ptr<Label>> globalLabels_;
  std::vector<const Label *> globalLabelOrder_;
  std::unordered_map<std::string, std::string> globalDefs_;
  std::unordered_map<std::string, std::string> symbolAliases_;
  std::unordered_map<std::string, std::string> *localDefs_ = nullptr;
  std::array<std::unordered_map<std::string, const Label *>, 4>
      engineLabelLookup_;
  std::array<std::vector<const Label *>, 4> engineLabelOrder_;
  std::array<std::vector<std::unique_ptr<Label>>, 4> engineLabelStorage_;
  std::unordered_map<uint32_t, uint32_t> initials_;
  bool hasInitials_ = false;
};

Program Impl::run() {
  std::ifstream input(path_);
  if (!input)
    fail(0, "cannot open input file '" + path_ + "': " + std::strerror(errno));
  std::string line;
  unsigned lineNumber = 0;
  while (std::getline(input, line)) {
    ++lineNumber;
    currentLine_ = lineNumber;
    currentRawLine_ = line;
    parseLine(line);
  }
  if (input.bad())
    fail(0, "failed while reading input file '" + path_ + "'");
  return finish();
}

} // namespace

Program assembleFile(const std::string &path) { return Impl(path).run(); }

} // namespace gsnn::as

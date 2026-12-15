#pragma once

#include "Assembler.h"

#include <string>

namespace gsnn::as {
void writeGnx(const std::string &path, const Program &program);
}

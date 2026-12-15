#ifndef GSNN_ISA_OPS_H
#define GSNN_ISA_OPS_H

#include "GSNN/Dialect/GSNNISA/IR/GSNNISADialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "GSNN/Dialect/GSNNISA/IR/GSNNISAOps.h.inc"

#endif
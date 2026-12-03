package bitgs.rtl

import bitgs.rtl.arithmetic.{
  Fp32AddPipeline,
  Fp32ClampedPositiveIntervalPipeline,
  Fp32FmaPipeline,
  Fp32MultiplyPipeline,
  Fp32PositiveIntervalPipeline,
  Fp32ScaledUInt48AddPipeline,
}
import circt.stage.ChiselStage

/** Emits real production arithmetic with a Yosys-compatible structural form.
  * The lowering options change only SystemVerilog syntax; the Chisel datapaths
  * and pipeline boundaries are identical to the tested arithmetic modules.
  */
object EmitProductionArithmetic extends App {
  private def options(directory: String): (Array[String], Array[String]) = (
    Array("--target-dir", s"../../.ae-build/rtl/production-arithmetic/$directory"),
    Array(
      "-disable-all-randomization",
      "-strip-debug-info",
      "-lowering-options=disallowLocalVariables,disallowDeclAssignments,disallowPackedArrays",
    ),
  )

  private val (addStageOptions, addFirtoolOptions) = options("fp32-add")
  ChiselStage.emitSystemVerilogFile(
    new Fp32AddPipeline,
    addStageOptions,
    addFirtoolOptions,
  )

  private val (multiplyStageOptions, multiplyFirtoolOptions) = options("fp32-multiply")
  ChiselStage.emitSystemVerilogFile(
    new Fp32MultiplyPipeline,
    multiplyStageOptions,
    multiplyFirtoolOptions,
  )

  private val (fmaStageOptions, fmaFirtoolOptions) = options("fp32-fma")
  ChiselStage.emitSystemVerilogFile(
    new Fp32FmaPipeline,
    fmaStageOptions,
    fmaFirtoolOptions,
  )

  private val (scaledAddStageOptions, scaledAddFirtoolOptions) =
    options("fp32-scaled-uint48-add")
  ChiselStage.emitSystemVerilogFile(
    new Fp32ScaledUInt48AddPipeline,
    scaledAddStageOptions,
    scaledAddFirtoolOptions,
  )

  private val (positiveIntervalStageOptions, positiveIntervalFirtoolOptions) =
    options("fp32-positive-interval")
  ChiselStage.emitSystemVerilogFile(
    new Fp32PositiveIntervalPipeline,
    positiveIntervalStageOptions,
    positiveIntervalFirtoolOptions,
  )

  private val (clampedIntervalStageOptions, clampedIntervalFirtoolOptions) =
    options("fp32-clamped-positive-interval")
  ChiselStage.emitSystemVerilogFile(
    new Fp32ClampedPositiveIntervalPipeline,
    clampedIntervalStageOptions,
    clampedIntervalFirtoolOptions,
  )
}

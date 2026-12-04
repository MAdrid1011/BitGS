package bitgs.rtl

import bitgs.rtl.cbru.{DiagonalPartialProductArray, PhysicalDppaBank}
import bitgs.rtl.dblu.DynamicBitLevelLoadingUnit
import bitgs.rtl.ppu.ProgressiveProjectionUnit
import bitgs.rtl.qisu.QuantizedIntervalSortingUnit
import circt.stage.ChiselStage

/** Emits the production-capacity modules whose hardware changes across an
  * ablation switch. These targets support bounded module-level lint without
  * flattening the complete 64-DPPA top four times.
  */
object EmitProductionConditionalModules extends App {
  private def options(directory: String): (Array[String], Array[String]) = (
    Array("--target-dir", s"../../.ae-build/rtl/production-modules/$directory"),
    Array(
      "-disable-all-randomization",
      "-strip-debug-info",
      "-lowering-options=disallowLocalVariables,disallowDeclAssignments,disallowPackedArrays",
    ),
  )

  private def emitPpu(mode: AblationMode, directory: String): Unit = {
    val (stageOptions, firtoolOptions) = options(directory)
    ChiselStage.emitSystemVerilogFile(
      new ProgressiveProjectionUnit(BitGSParameters(mode = mode)),
      stageOptions,
      firtoolOptions,
    )
  }

  private def emitQisu(mode: AblationMode, directory: String): Unit = {
    val (stageOptions, firtoolOptions) = options(directory)
    ChiselStage.emitSystemVerilogFile(
      new QuantizedIntervalSortingUnit(BitGSParameters(mode = mode)),
      stageOptions,
      firtoolOptions,
    )
  }

  private def emitDppa(mode: AblationMode, directory: String): Unit = {
    val (stageOptions, firtoolOptions) = options(directory)
    ChiselStage.emitSystemVerilogFile(
      new DiagonalPartialProductArray(BitGSParameters(mode = mode)),
      stageOptions,
      firtoolOptions,
    )
  }

  private def emitDblu(mode: AblationMode, directory: String): Unit = {
    val (stageOptions, firtoolOptions) = options(directory)
    ChiselStage.emitSystemVerilogFile(
      new DynamicBitLevelLoadingUnit(BitGSParameters(mode = mode)),
      stageOptions,
      firtoolOptions,
    )
  }

  emitPpu(AblationMode.Base, "ppu/dynamic_off")
  emitPpu(AblationMode.DynamicLoading, "ppu/dynamic_on")
  emitQisu(AblationMode.Base, "qisu/dynamic_off")
  emitQisu(AblationMode.DynamicLoading, "qisu/dynamic_on")
  emitDblu(AblationMode.Base, "dblu/dynamic_off")
  emitDblu(AblationMode.DynamicLoading, "dblu/dynamic_on")
  emitDppa(AblationMode.Base, "dppa/bit_rendering_off")
  emitDppa(AblationMode.BitRendering, "dppa/bit_rendering_on")
}

/** Emits the physical DPPA-bank shapes used by the production CBRU. Every
  * shape owns one context set. Product rows and checker lanes vary independently
  * so borrowed GCU multipliers do not duplicate DPPA control state.
  */
object EmitProductionDppaBanks extends App {
  private val parameters = BitGSParameters(mode = AblationMode.BitGS)

  private def emit(index: Int, directory: String): Unit = {
    ChiselStage.emitSystemVerilogFile(
      new PhysicalDppaBank(
        parameters,
        residentContexts = parameters.cbru.physicalDppaContexts(
          index,
          bitRendering = true,
        ),
        productMultipliers = parameters.cbru.physicalPartialProductMultipliers(
          index,
          bitRendering = true,
        ),
        roundingCheckerLanes = parameters.cbru.physicalRoundingCheckerLanes(
          index,
          bitRendering = true,
        ),
      ),
      Array("--target-dir", s"../../.ae-build/rtl/production-dppa-banks/$directory"),
      Array(
        "-disable-all-randomization",
        "-strip-debug-info",
        "-lowering-options=disallowLocalVariables,disallowDeclAssignments,disallowPackedArrays",
      ),
    )
  }

  emit(index = 0, directory = "dedicated")
  emit(
    index = parameters.cbru.reconfigurableDppaFirstPhysicalInstance,
    directory = "gcu-shared",
  )
  emit(
    index = parameters.cbru.physicalDppaInstances - 1,
    directory = "compact",
  )
}

package bitgs.rtl.qisu

import bitgs.rtl.{AblationMode, BitGSParameters}
import chisel3._
import chisel3.util.{Decoupled, log2Ceil}
import circt.stage.ChiselStage

/** Stage-3 QISU wrapper with an ablation-invariant external interface. */
final class QuantizedIntervalSortingUnit(parameters: BitGSParameters) extends Module {
  val io = IO(new Bundle {
    val tileStart = Flipped(Decoupled(UInt(24.W)))
    val intervalInput = Flipped(Decoupled(new QuantizedIntervalRecord(parameters)))
    val tileCommit = Flipped(Decoupled(Bool()))
    val orderedOutput = Decoupled(new OrderedGaussianRecord(parameters))
    val orderedTileId = Output(UInt(24.W))
    val refinementRequest = Decoupled(new DepthRefinementRequest(parameters))
    val refinementResponse = Flipped(Decoupled(new DepthRefinementResponse(parameters)))
    val heapCount = Output(UInt(log2Ceil(parameters.qisu.heapEntries + 1).W))
    val orderedOccupancy = Output(UInt(log2Ceil(parameters.qisu.orderedFifoEntries + 1).W))
    val busy = Output(Bool())
  })

  private val controller = Module(new MonotonicHeapController(parameters))
  controller.io.tileStart <> io.tileStart
  controller.io.intervalInput <> io.intervalInput
  controller.io.tileCommit <> io.tileCommit
  io.orderedOutput <> controller.io.orderedOutput
  io.orderedTileId := controller.io.orderedTileId
  io.refinementRequest <> controller.io.refinementRequest
  controller.io.refinementResponse <> io.refinementResponse
  io.heapCount := controller.io.heapCount
  io.orderedOccupancy := controller.io.orderedOccupancy
  io.busy := controller.io.busy
}

object EmitQisu extends App {
  ChiselStage.emitSystemVerilogFile(
    new QuantizedIntervalSortingUnit(BitGSParameters(mode = AblationMode.BitGS)),
    Array("--target-dir", "../../.ae-build/rtl/qisu"),
    Array("-disable-all-randomization", "-strip-debug-info"),
  )
}

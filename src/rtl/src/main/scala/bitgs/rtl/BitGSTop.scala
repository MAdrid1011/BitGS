package bitgs.rtl

import bitgs.rtl.cbru.{
  CrossChannelBitRenderingUnit,
  PixelContributionBatch,
  PixelStateAddress,
  PixelStateReadResult,
  PixelStateWrite,
}
import bitgs.rtl.dblu.{
  DramReadRequest,
  DramReadResponse,
  DynamicBitLevelLoadingUnit,
  RefinementLayerResponse,
  RefinementLoadRequest,
  RoundingFeaturePrediction,
  RoundingFeatureQuery,
  RoundingFeatureUpdate,
}
import bitgs.rtl.ppu.{
  GaussianGroupAttribute,
  LayeredGaussianGroupAttribute,
  ProgressiveProjectionUnit,
  ProjectedBatch,
  ProjectionBatch,
  ProjectionStateWriteBatch,
}
import bitgs.rtl.qisu.{
  DepthRefinementRequest,
  DepthRefinementResponse,
  OrderedGaussianRecord,
  QuantizedIntervalRecord,
  QuantizedIntervalSortingUnit,
}
import chisel3._
import chisel3.util.{Decoupled, log2Ceil}
import circt.stage.ChiselStage

/** Fixed external contract shared by all four BitGS ASIC ablations. */
final class BitGSTop(parameters: BitGSParameters) extends Module {
  val io = IO(new Bundle {
    val ppu = new Bundle {
      val groupTransformInput = Flipped(Decoupled(new GaussianGroupAttribute(parameters)))
      val groupTransformOutput = Decoupled(new LayeredGaussianGroupAttribute(parameters))
      val coarseInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
      val positionInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
      val shapeInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
      val combinedInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
      val stateWrite = Flipped(Decoupled(new ProjectionStateWriteBatch(parameters)))
      val completion = Decoupled(new ProjectedBatch(parameters))
      val tileColumns = Input(UInt(16.W))
      val tileRows = Input(UInt(16.W))
      val idle = Output(Bool())
    }
    val qisu = new Bundle {
      val tileStart = Flipped(Decoupled(UInt(24.W)))
      val intervalInput = Flipped(Decoupled(new QuantizedIntervalRecord(parameters)))
      val tileCommit = Flipped(Decoupled(Bool()))
      val orderedOutput = Decoupled(new OrderedGaussianRecord(parameters))
      val orderedTileId = Output(UInt(24.W))
      val refinementRequest = Decoupled(new DepthRefinementRequest(parameters))
      val refinementResponse = Flipped(Decoupled(new DepthRefinementResponse(parameters)))
      val busy = Output(Bool())
    }
    val dblu = new Bundle {
      val query = Flipped(Decoupled(new RoundingFeatureQuery(parameters)))
      val prediction = Decoupled(new RoundingFeaturePrediction(parameters))
      val update = Flipped(Decoupled(new RoundingFeatureUpdate(parameters)))
      val load = Flipped(Decoupled(new RefinementLoadRequest(parameters)))
      val flushAssembly = Input(Bool())
      val dramRequest = Decoupled(new DramReadRequest(parameters))
      val dramResponse = Flipped(Decoupled(new DramReadResponse(parameters)))
      val refinement = Decoupled(new RefinementLayerResponse(parameters))
      val idle = Output(Bool())
    }
    val cbru = new Bundle {
      val contribution = Flipped(Decoupled(new PixelContributionBatch(parameters)))
      val pixelWrite = Flipped(Decoupled(new PixelStateWrite(parameters)))
      val pixelRead = Flipped(Decoupled(new PixelStateAddress(parameters)))
      val pixelReadResult = Decoupled(new PixelStateReadResult(parameters))
      val completedContributions = Output(UInt(32.W))
      val generatedBlocks = Output(UInt(64.W))
      val activeDppaInstances = Output(UInt(log2Ceil(parameters.cbru.maximumDppaInstances + 1).W))
      val busy = Output(Bool())
    }
  })

  private val ppu = Module(new ProgressiveProjectionUnit(parameters))
  private val qisu = Module(new QuantizedIntervalSortingUnit(parameters))
  private val dblu = Module(new DynamicBitLevelLoadingUnit(parameters))
  private val cbru = Module(new CrossChannelBitRenderingUnit(parameters))

  ppu.io.groupTransformInput <> io.ppu.groupTransformInput
  io.ppu.groupTransformOutput <> ppu.io.groupTransformOutput
  ppu.io.coarseInput <> io.ppu.coarseInput
  ppu.io.positionInput <> io.ppu.positionInput
  ppu.io.shapeInput <> io.ppu.shapeInput
  ppu.io.combinedInput <> io.ppu.combinedInput
  ppu.io.stateWrite <> io.ppu.stateWrite
  io.ppu.completion <> ppu.io.completion
  ppu.io.tileColumns := io.ppu.tileColumns
  ppu.io.tileRows := io.ppu.tileRows
  io.ppu.idle := ppu.io.idle

  qisu.io.tileStart <> io.qisu.tileStart
  qisu.io.intervalInput <> io.qisu.intervalInput
  qisu.io.tileCommit <> io.qisu.tileCommit
  io.qisu.orderedOutput <> qisu.io.orderedOutput
  io.qisu.orderedTileId := qisu.io.orderedTileId
  io.qisu.refinementRequest <> qisu.io.refinementRequest
  qisu.io.refinementResponse <> io.qisu.refinementResponse
  io.qisu.busy := qisu.io.busy

  dblu.io.query <> io.dblu.query
  io.dblu.prediction <> dblu.io.prediction
  dblu.io.update <> io.dblu.update
  dblu.io.load <> io.dblu.load
  dblu.io.flushAssembly := io.dblu.flushAssembly
  io.dblu.dramRequest <> dblu.io.dramRequest
  dblu.io.dramResponse <> io.dblu.dramResponse
  io.dblu.refinement <> dblu.io.refinement
  io.dblu.idle := dblu.io.idle

  cbru.io.contribution <> io.cbru.contribution
  cbru.io.pixelWrite <> io.cbru.pixelWrite
  cbru.io.pixelRead <> io.cbru.pixelRead
  io.cbru.pixelReadResult <> cbru.io.pixelReadResult
  io.cbru.completedContributions := cbru.io.completedContributions
  io.cbru.generatedBlocks := cbru.io.generatedBlocks
  io.cbru.activeDppaInstances := cbru.io.activeDppaInstances
  io.cbru.busy := cbru.io.busy
}

object EmitBitGSAblations extends App {
  AblationMode.all.foreach { mode =>
    ChiselStage.emitSystemVerilogFile(
      new BitGSTop(BitGSParameters(mode = mode)),
      Array("--target-dir", s"../../.ae-build/rtl/top/${mode.id}"),
      Array("-disable-all-randomization", "-strip-debug-info"),
    )
  }
}

object EmitBitGSVerificationAblations extends App {
  AblationMode.all.foreach { mode =>
    ChiselStage.emitSystemVerilogFile(
      new BitGSTop(BitGSParameters.verification(mode)),
      Array("--target-dir", s"../../.ae-build/rtl/top-verification/${mode.id}"),
      Array("-disable-all-randomization", "-strip-debug-info"),
    )
  }
}

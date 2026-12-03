package bitgs.rtl.ppu

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.log2Ceil

object ProjectionWorkKind {
  val bits: Int = 2
  val coarse: UInt = 0.U(bits.W)
  val position: UInt = 1.U(bits.W)
  val shape: UInt = 2.U(bits.W)
  val combined: UInt = 3.U(bits.W)
}

final class ProjectionTask(parameters: BitGSParameters) extends Bundle {
  private val layerBits = log2Ceil(parameters.ppu.refinementLayers + 1)
  private val stateAddressBits = log2Ceil(
    parameters.ppu.projectionStateBanks * parameters.ppu.projectionStateRowsPerBank,
  )

  val gaussianId = UInt(24.W)
  val stateAddress = UInt(stateAddressBits.W)
  val currentLayer = UInt(layerBits.W)
  val remainingLayers = UInt(layerBits.W)
}

final class ProjectionState(parameters: BitGSParameters) extends Bundle {
  private val coordinateBits = parameters.ppu.coordinateBits

  val screenX = UInt(coordinateBits.W)
  val screenY = UInt(coordinateBits.W)
  val depth = UInt(coordinateBits.W)
  val radius = UInt(coordinateBits.W)
  val deltaX = UInt(coordinateBits.W)
  val deltaY = UInt(coordinateBits.W)
  val deltaDepth = UInt(coordinateBits.W)
  val deltaRadius = UInt(coordinateBits.W)
}

final class ProjectionBatch(parameters: BitGSParameters) extends Bundle {
  val kind = UInt(ProjectionWorkKind.bits.W)
  val count = UInt(log2Ceil(parameters.ppu.lanes + 1).W)
  val tasks = Vec(parameters.ppu.lanes, new ProjectionTask(parameters))
}

final class ProjectionExecutionBatch(parameters: BitGSParameters) extends Bundle {
  val work = new ProjectionBatch(parameters)
  val states = Vec(parameters.ppu.lanes, new ProjectionState(parameters))
}

final class ProjectionStateWrite(parameters: BitGSParameters) extends Bundle {
  private val stateAddressBits = log2Ceil(
    parameters.ppu.projectionStateBanks * parameters.ppu.projectionStateRowsPerBank,
  )

  val valid = Bool()
  val address = UInt(stateAddressBits.W)
  val state = new ProjectionState(parameters)
}

final class ProjectionStateWriteBatch(parameters: BitGSParameters) extends Bundle {
  val lanes = Vec(parameters.ppu.lanes, new ProjectionStateWrite(parameters))
}

final class ProjectedTask(parameters: BitGSParameters) extends Bundle {
  val task = new ProjectionTask(parameters)
  val state = new ProjectionState(parameters)
  val tileMinX = SInt(16.W)
  val tileMaxX = SInt(16.W)
  val tileMinY = SInt(16.W)
  val tileMaxY = SInt(16.W)
  val outsideScreen = Bool()
}

final class ProjectedBatch(parameters: BitGSParameters) extends Bundle {
  val kind = UInt(ProjectionWorkKind.bits.W)
  val count = UInt(log2Ceil(parameters.ppu.lanes + 1).W)
  val tasks = Vec(parameters.ppu.lanes, new ProjectedTask(parameters))
}

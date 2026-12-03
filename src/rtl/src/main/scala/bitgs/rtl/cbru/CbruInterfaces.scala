package bitgs.rtl.cbru

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.log2Ceil

final class DiagonalProductTask(parameters: BitGSParameters) extends Bundle {
  val buffer = UInt(log2Ceil(parameters.cbru.pixelStateBuffers).W)
  val contextId = UInt(log2Ceil(parameters.cbru.contexts).W)
  val pixelIndex = UInt(log2Ceil(parameters.cbru.pixelsPerBuffer).W)
  val accumulator = Vec(parameters.cbru.colorChannels, UInt(32.W))
  val visibility = UInt(32.W)
  val color = Vec(parameters.cbru.colorChannels, UInt(32.W))
  val nextTransmittance = UInt(32.W)
}

final class DiagonalProductResult(parameters: BitGSParameters) extends Bundle {
  val buffer = UInt(log2Ceil(parameters.cbru.pixelStateBuffers).W)
  val contextId = UInt(log2Ceil(parameters.cbru.contexts).W)
  val pixelIndex = UInt(log2Ceil(parameters.cbru.pixelsPerBuffer).W)
  val color = Vec(parameters.cbru.colorChannels, UInt(32.W))
  val nextTransmittance = UInt(32.W)
  val generatedBlocks = Vec(parameters.cbru.colorChannels, UInt(6.W))
  val completedDiagonals = Vec(parameters.cbru.colorChannels, UInt(4.W))
}

final class PixelState(parameters: BitGSParameters) extends Bundle {
  val color = Vec(parameters.cbru.colorChannels, UInt(32.W))
  val transmittance = UInt(32.W)
}

final class GaussianContributionTask(parameters: BitGSParameters) extends Bundle {
  val buffer = UInt(log2Ceil(parameters.cbru.pixelStateBuffers).W)
  val contextId = UInt(log2Ceil(parameters.cbru.contexts).W)
  val pixelIndex = UInt(log2Ceil(parameters.cbru.pixelsPerBuffer).W)
  val state = new PixelState(parameters)
  val alpha = UInt(32.W)
  val color = Vec(parameters.cbru.colorChannels, UInt(32.W))
}

final class GaussianContributionResult(parameters: BitGSParameters) extends Bundle {
  val buffer = UInt(log2Ceil(parameters.cbru.pixelStateBuffers).W)
  val productTask = new DiagonalProductTask(parameters)
  val nextTransmittance = UInt(32.W)
}

final class RenderedContribution(parameters: BitGSParameters) extends Bundle {
  val buffer = UInt(log2Ceil(parameters.cbru.pixelStateBuffers).W)
  val nextTransmittance = UInt(32.W)
  val product = new DiagonalProductResult(parameters)
}

final class PixelContributionInput(parameters: BitGSParameters) extends Bundle {
  val buffer = UInt(log2Ceil(parameters.cbru.pixelStateBuffers).W)
  val contextId = UInt(log2Ceil(parameters.cbru.contexts).W)
  val pixelIndex = UInt(log2Ceil(parameters.cbru.pixelsPerBuffer).W)
  val alpha = UInt(32.W)
  val color = Vec(parameters.cbru.colorChannels, UInt(32.W))
}

/** One cycle of the six-SIMD4 GCU input contract. Invalid lanes are ignored. */
final class PixelContributionBatch(parameters: BitGSParameters) extends Bundle {
  val valid = UInt(parameters.cbru.contributionLanes.W)
  val lanes = Vec(
    parameters.cbru.contributionLanes,
    new PixelContributionInput(parameters),
  )
}

final class PixelStateAddress(parameters: BitGSParameters) extends Bundle {
  val buffer = UInt(log2Ceil(parameters.cbru.pixelStateBuffers).W)
  val pixelIndex = UInt(log2Ceil(parameters.cbru.pixelsPerBuffer).W)
}

final class PixelStateWrite(parameters: BitGSParameters) extends Bundle {
  val address = new PixelStateAddress(parameters)
  val state = new PixelState(parameters)
}

final class PixelStateReadResult(parameters: BitGSParameters) extends Bundle {
  val address = new PixelStateAddress(parameters)
  val state = new PixelState(parameters)
}

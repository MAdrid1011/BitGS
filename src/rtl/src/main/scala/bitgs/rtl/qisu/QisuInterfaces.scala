package bitgs.rtl.qisu

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.log2Ceil

final class QuantizedIntervalRecord(parameters: BitGSParameters) extends Bundle {
  private val layerBits = log2Ceil(parameters.ppu.refinementLayers + 1)
  private val usedBits = 32 + 32 + 24 + layerBits + 1

  val lower = UInt(32.W)
  val upper = UInt(32.W)
  val gaussianId = UInt(24.W)
  val currentLayer = UInt(layerBits.W)
  val valid = Bool()
  val reserved = UInt((parameters.qisu.heapRecordBits - usedBits).W)
}

final class OrderedGaussianRecord(parameters: BitGSParameters) extends Bundle {
  private val layerBits = log2Ceil(parameters.ppu.refinementLayers + 1)
  private val usedBits = 32 + 24 + layerBits

  val depth = UInt(32.W)
  val gaussianId = UInt(24.W)
  val currentLayer = UInt(layerBits.W)
  val reserved = UInt((parameters.qisu.orderedFifoRecordBits - usedBits).W)
}

final class DepthRefinementRequest(parameters: BitGSParameters) extends Bundle {
  private val nodeBits = log2Ceil(parameters.qisu.heapEntries)
  private val layerBits = log2Ceil(parameters.ppu.refinementLayers + 1)

  val tileId = UInt(24.W)
  val nodeIndex = UInt(nodeBits.W)
  val gaussianId = UInt(24.W)
  val nextLayer = UInt(layerBits.W)
  val previousLower = UInt(32.W)
  val previousUpper = UInt(32.W)
}

final class DepthRefinementResponse(parameters: BitGSParameters) extends Bundle {
  private val nodeBits = log2Ceil(parameters.qisu.heapEntries)
  private val layerBits = log2Ceil(parameters.ppu.refinementLayers + 1)

  val nodeIndex = UInt(nodeBits.W)
  val gaussianId = UInt(24.W)
  val currentLayer = UInt(layerBits.W)
  val lower = UInt(32.W)
  val upper = UInt(32.W)
}

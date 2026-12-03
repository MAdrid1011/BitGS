package bitgs.rtl.dblu

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.log2Ceil

final class RefinementLoadRequest(parameters: BitGSParameters) extends Bundle {
  val gaussianId = UInt(24.W)
  val gaussianInGroup = UInt(log2Ceil(parameters.ppu.groupSize).W)
  val attributeStream = UInt(8.W)
  val currentLayer = UInt(log2Ceil(parameters.ppu.refinementLayers + 1).W)
  val additionalLayers = UInt(log2Ceil(parameters.ppu.refinementLayers + 1).W)
  val firstLayerAddress = UInt(64.W)
  val layerStrideBytes = UInt(64.W)
  val waitingContexts = UInt(parameters.cbru.contexts.W)
}

final class DramReadRequest(parameters: BitGSParameters) extends Bundle {
  val address = UInt(64.W)
  val tag = UInt(log2Ceil(parameters.dblu.burstAssemblyEntries).W)
}

final class DramReadResponse(parameters: BitGSParameters) extends Bundle {
  val tag = UInt(log2Ceil(parameters.dblu.burstAssemblyEntries).W)
  val data = UInt((parameters.dram.burstBytes * 8).W)
}

final class RefinementLayerResponse(parameters: BitGSParameters) extends Bundle {
  val gaussianId = UInt(24.W)
  val attributeStream = UInt(8.W)
  val layer = UInt(log2Ceil(parameters.ppu.refinementLayers + 1).W)
  val correction = UInt(parameters.cbru.digitBits.W)
  val waitingContexts = UInt(parameters.cbru.contexts.W)
  val last = Bool()
}

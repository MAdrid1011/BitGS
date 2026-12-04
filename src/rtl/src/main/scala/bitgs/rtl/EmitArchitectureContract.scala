package bitgs.rtl

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}

/** Emits the production RTL parameters consumed by the cycle model. The
  * generated contract is compared with configs/hardware/bitgs_asic.json by
  * the AE gate so Chisel and PyTorch cannot silently drift apart.
  */
object EmitArchitectureContract extends App {
  private val parameters = BitGSParameters()
  private val output = Paths.get(
    sys.props.getOrElse(
      "bitgs.contract.path",
      "../../.ae-build/rtl/architecture-contract.json",
    ),
  )
  Files.createDirectories(output.getParent)

  private val contract = s"""{
    "clock_hz": ${parameters.clockHz},
    "dram": {
      "peak_read_bytes_per_second": ${parameters.dram.peakReadBytesPerSecond},
      "burst_bytes": ${parameters.dram.burstBytes},
      "cold_read_latency_cycles": ${parameters.dram.coldReadLatencyCycles},
      "maximum_outstanding_reads": ${parameters.dram.maximumOutstandingReads}
    },
    "ppu": {
      "lanes": ${parameters.ppu.lanes},
      "group_size": ${parameters.ppu.groupSize},
      "coarse_batch_cycles": ${parameters.ppu.coarseBatchCycles},
      "position_refinement_batch_cycles": ${parameters.ppu.positionRefinementBatchCycles},
      "shape_refinement_batch_cycles": ${parameters.ppu.shapeRefinementBatchCycles},
      "combined_refinement_batch_cycles": ${parameters.ppu.combinedRefinementBatchCycles},
      "refinement_layers": ${parameters.ppu.refinementLayers}
    },
    "qisu": {
      "keys_per_cycle": ${parameters.qisu.keysPerCycle},
      "baseline_radix_passes": ${parameters.qisu.baselineRadixPasses},
      "heap_compare_width": ${parameters.qisu.heapCompareWidth},
      "ordered_fifo_entries": ${parameters.qisu.orderedFifoEntries}
    },
    "dblu": {
      "rf_cam_entries": ${parameters.dblu.roundingFeatureEntries},
      "request_merge_entries": ${parameters.dblu.requestMergeEntries},
      "burst_assembly_entries": ${parameters.dblu.burstAssemblyEntries},
      "cam_lookup_cycles": ${parameters.dblu.camLookupCycles},
      "request_merge_cycles": ${parameters.dblu.requestMergeCycles}
    },
    "cbru": {
      "gcu_lanes": ${parameters.cbru.gcuLanes},
      "pixels_per_gcu_lane": ${parameters.cbru.pixelsPerGcuLane},
      "contexts": ${parameters.cbru.contexts},
      "dppa_contexts": ${parameters.cbru.dppaContexts},
      "color_channels": ${parameters.cbru.colorChannels},
      "significand_bits": ${parameters.cbru.significandBits},
      "digit_bits": ${parameters.cbru.digitBits},
      "digits_per_operand": ${parameters.cbru.digitsPerOperand},
      "partial_product_multipliers": ${parameters.cbru.partialProductMultipliers},
      "reference_blending_lanes": ${parameters.cbru.referenceBlendingLanes},
      "dppa_instances": ${parameters.cbru.dedicatedDppaInstances},
      "reconfigurable_dppa_instances": ${parameters.cbru.reconfigurableDppaInstances},
      "rounding_check_contexts_per_instance_per_cycle": ${parameters.cbru.roundingCheckContextsPerInstancePerCycle},
      "diagonal_rounding_check_cycles": ${parameters.cbru.diagonalRoundingCheckCycles},
      "pixel_state_banks": ${parameters.cbru.pixelStateBanks},
      "partial_product_reuse_slots": ${parameters.cbru.partialProductReuseSlots},
      "partial_product_reuse_table_bytes": ${parameters.cbru.partialProductReuseTableBytes},
      "partial_product_reuse_entry_bits": ${parameters.cbru.partialProductReuseEntryBits},
      "partial_product_reuse_entries_per_slot": ${parameters.cbru.partialProductReuseEntriesPerSlot}
    }
  }
  """
  Files.writeString(output, contract, StandardCharsets.UTF_8)
}

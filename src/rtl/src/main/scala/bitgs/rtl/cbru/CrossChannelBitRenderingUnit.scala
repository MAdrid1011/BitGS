package bitgs.rtl.cbru

import bitgs.rtl.{AblationMode, BitGSParameters, CbruParameters}
import chisel3._
import chisel3.util.{
  Cat,
  Decoupled,
  Mux1H,
  PopCount,
  PriorityEncoderOH,
  Queue,
  RegEnable,
  log2Ceil,
}
import circt.stage.ChiselStage

/** Six-SIMD4 GCU front end, banked pixel state, and 46-bank CBRU with
  * eighteen reconfigurable GCU product rows.
  */
final class CrossChannelBitRenderingUnit(parameters: BitGSParameters) extends Module {
  private val inputLanes = parameters.cbru.contributionLanes
  private val dppaInstances = parameters.cbru.maximumDppaInstances
  private val physicalDppaInstances = parameters.cbru.physicalDppaInstances
  private val physicalBanks = parameters.cbru.pixelStateBanks
  private val bankBits = log2Ceil(parameters.cbru.pixelStateBanksPerBuffer)

  val io = IO(new Bundle {
    val contribution = Flipped(Decoupled(new PixelContributionBatch(parameters)))
    val pixelWrite = Flipped(Decoupled(new PixelStateWrite(parameters)))
    val pixelRead = Flipped(Decoupled(new PixelStateAddress(parameters)))
    val pixelReadResult = Decoupled(new PixelStateReadResult(parameters))
    val completedContributions = Output(UInt(32.W))
    val generatedBlocks = Output(UInt(64.W))
    val activeDppaInstances = Output(UInt(log2Ceil(dppaInstances + 1).W))
    val busy = Output(Bool())
  })

  private val pixels = Module(new TilePixelStateBuffer(parameters))
  private val gcus = Seq.fill(inputLanes)(Module(new GaussianContributionUnit(parameters)))
  private val gcuInputQueues = Seq.fill(inputLanes)(Module(new Queue(
    new GaussianContributionTask(parameters),
    2,
  )))
  private val cpc = Module(new CrossChannelProductCompactor(parameters))

  private val pendingReadValid = RegNext(
    Mux(io.contribution.fire, io.contribution.bits.valid, 0.U),
    0.U,
  )
  private val pendingRead = RegEnable(io.contribution.bits, io.contribution.fire)
  private val inFlightContributions = RegInit(0.U(32.W))
  private val completedContributions = RegInit(0.U(32.W))
  private val generatedBlocks = RegInit(0.U(64.W))
  private val readCapturePending = RegInit(false.B)
  private val readResultValid = RegInit(false.B)
  private val readAddress = Reg(new PixelStateAddress(parameters))
  private val readResult = Reg(new PixelStateReadResult(parameters))

  private val renderingIdle = inFlightContributions === 0.U
  io.completedContributions := completedContributions
  io.generatedBlocks := generatedBlocks
  io.activeDppaInstances := cpc.io.activeInstances
  io.busy := !renderingIdle || pendingReadValid.orR ||
    readCapturePending || readResultValid

  pixels.io.runtimeReadValid := Mux(
    io.contribution.valid,
    io.contribution.bits.valid,
    0.U,
  )
  pixels.io.runtimeReadFire := io.contribution.fire
  for (lane <- 0 until inputLanes) {
    pixels.io.runtimeReadBuffer(lane) := io.contribution.bits.lanes(lane).buffer
    pixels.io.runtimeReadPixel(lane) := io.contribution.bits.lanes(lane).pixelIndex
  }

  private val inputQueueAvailable = VecInit(gcuInputQueues.map(_.io.count === 0.U))
  private val requestedQueuesAvailable = VecInit((0 until inputLanes).map { lane =>
    !io.contribution.bits.valid(lane) || inputQueueAvailable(lane)
  }).asUInt.andR
  io.contribution.ready := io.contribution.bits.valid.orR &&
    requestedQueuesAvailable && pixels.io.runtimeClaimAccepted &&
    !io.pixelWrite.valid && !io.pixelRead.valid &&
    !readCapturePending && !readResultValid

  for (lane <- 0 until inputLanes) {
    val queue = gcuInputQueues(lane)
    val gcu = gcus(lane)
    queue.io.enq.valid := pendingReadValid(lane)
    queue.io.enq.bits.buffer := pendingRead.lanes(lane).buffer
    queue.io.enq.bits.contextId := pendingRead.lanes(lane).contextId
    queue.io.enq.bits.pixelIndex := pendingRead.lanes(lane).pixelIndex
    queue.io.enq.bits.state := pixels.io.runtimeReadData(lane)
    queue.io.enq.bits.alpha := pendingRead.lanes(lane).alpha
    queue.io.enq.bits.color := pendingRead.lanes(lane).color
    when(pendingReadValid(lane)) {
      assert(queue.io.enq.ready)
    }
    gcu.io.input <> queue.io.deq
    cpc.io.input(lane) <> gcu.io.output
  }

  private def resultBank(result: DiagonalProductResult): UInt = {
    Cat(result.buffer, result.pixelIndex(bankBits - 1, 0))
  }

  private val completionByBank = Seq.tabulate(physicalBanks) { bank =>
    val candidates = VecInit((0 until physicalDppaInstances).map { index =>
      cpc.io.output(index).valid && resultBank(cpc.io.output(index).bits) === bank.U
    })
    val selected = PriorityEncoderOH(candidates.asUInt)
    pixels.io.runtimeWritePixel(bank) := Mux1H(
      selected,
      cpc.io.output.take(physicalDppaInstances).map(_.bits.pixelIndex),
    )
    pixels.io.runtimeWriteData(bank).color := Mux1H(
      selected,
      cpc.io.output.take(physicalDppaInstances).map(_.bits.color),
    )
    pixels.io.runtimeWriteData(bank).transmittance := Mux1H(
      selected,
      cpc.io.output.take(physicalDppaInstances).map(_.bits.nextTransmittance),
    )
    selected
  }
  private val completionSelected = Wire(Vec(dppaInstances, Bool()))
  for (index <- 0 until dppaInstances) {
    completionSelected(index) := (if (index < physicalDppaInstances) {
      completionByBank.map(_(index)).reduce(_ || _)
    } else {
      false.B
    })
    cpc.io.output(index).ready := completionSelected(index)
  }
  pixels.io.runtimeWriteValid := VecInit(completionByBank.map(_.orR)).asUInt
  assert(PopCount(completionSelected) <= physicalBanks.U)

  private val acceptedCount = Mux(
    io.contribution.fire,
    PopCount(io.contribution.bits.valid),
    0.U,
  )
  private val completionCount = PopCount(completionSelected)
  inFlightContributions := inFlightContributions + acceptedCount - completionCount
  when(completionCount.orR) {
    completedContributions := completedContributions + completionCount
    val blockTotal = (0 until physicalDppaInstances).map { index =>
      Mux(
        completionSelected(index),
        cpc.io.output(index).bits.generatedBlocks.reduce(_ +& _),
        0.U,
      )
    }.reduce(_ +& _)
    generatedBlocks := generatedBlocks + blockTotal
  }

  io.pixelWrite.ready := renderingIdle && !io.contribution.valid &&
    !io.pixelRead.valid && !readCapturePending && !readResultValid
  io.pixelRead.ready := renderingIdle && !io.contribution.valid &&
    !io.pixelWrite.valid && !readCapturePending && !readResultValid
  pixels.io.writeEnable := io.pixelWrite.fire
  pixels.io.writeBuffer := io.pixelWrite.bits.address.buffer
  pixels.io.writePixel := io.pixelWrite.bits.address.pixelIndex
  pixels.io.writeData := io.pixelWrite.bits.state
  pixels.io.readEnable := io.pixelRead.fire
  pixels.io.readBuffer := io.pixelRead.bits.buffer
  pixels.io.readPixel := io.pixelRead.bits.pixelIndex

  when(io.pixelRead.fire) {
    readAddress := io.pixelRead.bits
    readCapturePending := true.B
  }
  when(readCapturePending) {
    readResult.address := readAddress
    readResult.state := pixels.io.readData
    readCapturePending := false.B
    readResultValid := true.B
  }
  io.pixelReadResult.valid := readResultValid
  io.pixelReadResult.bits := readResult
  when(io.pixelReadResult.fire) {
    readResultValid := false.B
  }
}

object EmitCbru extends App {
  ChiselStage.emitSystemVerilogFile(
    new CrossChannelBitRenderingUnit(BitGSParameters(mode = AblationMode.BitGS)),
    Array("--target-dir", "../../.ae-build/rtl/cbru"),
    Array(
      "-disable-all-randomization",
      "-strip-debug-info",
      "-lowering-options=disallowLocalVariables,disallowDeclAssignments,disallowPackedArrays",
    ),
  )
}

object EmitCbruThroughputAblations extends App {
  private val throughputInputLanes = sys.env
    .get("BITGS_CBRU_THROUGHPUT_INPUT_LANES")
    .fold(1)(_.toInt)
  private val throughputCheckerLanes = sys.env
    .get("BITGS_CBRU_THROUGHPUT_CHECKER_LANES")
    .fold(CbruParameters().roundingCheckContextsPerInstancePerCycle)(_.toInt)
  require(throughputInputLanes >= 1 && throughputInputLanes <= 4)
  require(throughputCheckerLanes > 0)
  private val throughputDppaInstances = throughputInputLanes
  AblationMode.all.foreach { mode =>
    val parameters = BitGSParameters(
      mode = mode,
      cbru = bitgs.rtl.CbruParameters(
        pixelsPerBuffer = 64,
        pixelStateBanksPerBuffer = 8,
        gcuLanes = throughputInputLanes,
        pixelsPerGcuLane = 1,
        dppaContexts = CbruParameters().dppaContexts,
        dedicatedDppaInstances = throughputDppaInstances,
        reconfigurableDppaInstances = 0,
        roundingCheckContextsPerInstancePerCycle = throughputCheckerLanes,
      ),
    )
    ChiselStage.emitSystemVerilogFile(
      new CrossChannelBitRenderingUnit(parameters),
      Array("--target-dir", s"../../.ae-build/rtl/cbru-throughput/${mode.id}"),
      Array("-disable-all-randomization", "-strip-debug-info"),
    )
  }
}

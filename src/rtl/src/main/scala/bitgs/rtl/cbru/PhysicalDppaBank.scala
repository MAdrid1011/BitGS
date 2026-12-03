package bitgs.rtl.cbru

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.{Decoupled, RRArbiter, log2Ceil}

/** One externally visible DPPA bank. Reconfigurable banks retain a single
  * request/result port but partition the twelve resident contexts and 36
  * product slots into two six-context, 18-slot physical rows. The split keeps
  * the logical bank capacity while preventing a quadratic 36-slot compactor.
  */
final class PhysicalDppaBank(
  parameters: BitGSParameters,
  residentContexts: Int,
  productMultipliers: Int,
  roundingCheckerLanes: Int,
) extends Module {
  private val baseMultipliers = parameters.cbru.partialProductMultipliers
  private val rows = productMultipliers / baseMultipliers
  require(rows == 1 || rows == 2)
  require(productMultipliers == rows * baseMultipliers)
  require(residentContexts % rows == 0)
  require(roundingCheckerLanes >= rows)

  private val contextsPerRow = residentContexts / rows
  private val baseCheckerLanes = roundingCheckerLanes / rows
  private val extraCheckerLanes = roundingCheckerLanes % rows

  val io = IO(new Bundle {
    val input = Flipped(Decoupled(new DiagonalProductTask(parameters)))
    val output = Decoupled(new DiagonalProductResult(parameters))
    val activeContexts = Output(UInt(log2Ceil(residentContexts + 1).W))
    val busy = Output(Bool())
  })

  private val row = Seq.tabulate(rows) { index =>
    Module(new DiagonalPartialProductArray(
      parameters,
      residentContexts = contextsPerRow,
      productMultipliers = baseMultipliers,
      roundingCheckerLanes = baseCheckerLanes +
        (if (index < extraCheckerLanes) 1 else 0),
    ))
  }

  if (rows == 1) {
    row.head.io.input <> io.input
    io.output <> row.head.io.output
  } else {
    val preferSecond = RegInit(false.B)
    val firstReady = row.head.io.input.ready
    val secondReady = row(1).io.input.ready
    val chooseSecond = secondReady && (!firstReady || preferSecond)

    row.head.io.input.valid := io.input.valid && !chooseSecond
    row(1).io.input.valid := io.input.valid && chooseSecond
    row.foreach(_.io.input.bits := io.input.bits)
    io.input.ready := firstReady || secondReady
    when(io.input.fire) {
      preferSecond := !chooseSecond
    }

    val outputArbiter = Module(
      new RRArbiter(new DiagonalProductResult(parameters), rows),
    )
    for (index <- 0 until rows) {
      outputArbiter.io.in(index) <> row(index).io.output
    }
    io.output <> outputArbiter.io.out
  }

  io.activeContexts := row.map(_.io.activeContexts).reduce(_ +& _)
  io.busy := row.map(_.io.busy).reduce(_ || _)
}

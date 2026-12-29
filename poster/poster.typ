// ---- theme
#import "@preview/aatts:0.2.0": constants, poster

// ---- partials
#import "partials/helpers.typ": gap, meta
#import "partials/plugins.typ": qr
#import "partials/content.typ": byline, imrad-table, references
#import "partials/displays.typ": quoted
#import "partials/architecture.typ": pipeline, block-diagram

#show: poster.theme.style.with(paper: "a1")
#set text(size: 0.68em)
#set document(
  title: "Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation",
  author: "Jérémy Saura-Del Fabbro",
  date: auto,
)

// ============================================================
// Header
// ============================================================

#let hero = (
  title: block(width: 100%)[
    #v(-1em)
    #set par(justify: false)
    #align(center)[
      #set par(leading: 0.3em)
      #text(size: 0.68em)[Scalable Neural Decoders for Practical \ Fault-Tolerant Quantum Computation] \
      #text(size: 0.46em, weight: "regular", fill: rgb("#0B8F7F"))[What does a neural decoder generalise to?]
    ]
    #v(-0.85em)
    #line(length: 100%, stroke: 9pt + rgb("#36dac4"))
    #v(-1.2em)
  ],
  meta-top: [
    #grid(
      columns: (1fr, 2fr, 1fr),
      align: (left + horizon, center + horizon, right + horizon),
      // Logo gauche (MVA)
      image("assets/logo_mva.png", width: 100%),
      
      // Centre : Nom, email, et affiliation/projet
      stack(
        dir: ttb,
        spacing: 0.8em, // <-- augmentez si besoin (ex: 1em)
        align(center)[#text(weight: "bold", size: 1.3em)[Jérémy Saura-Del Fabbro]],
        align(center)[#text(fill: luma(100), size: 0.9em)[jeremy.saura\@ens-paris-saclay.fr]],
        align(center)[#meta[Master MVA — ENS Paris-Saclay | Deep Learning project · 2026]],
      ),
      
      // Logo droite (ENS Paris-Saclay) - pensez à adapter le nom du fichier
      image("assets/logo_ens.png", width: 100%),
    )
  ],
)

// ============================================================
// Body
// ============================================================

#let teal = rgb("#0B8F7F")
#show heading.where(level: 2): it => block(above: 0.68em, below: 0.45em, {
  set par(justify: false)
  text(size: 0.6em, fill: teal, it.body)
})

// one-sentence takeaway above a figure
#let takeaway(body) = block(width: 100%, fill: teal.lighten(88%), inset: 0.6em, radius: 0.3em, below: 0.8em, strong(body))
#let plot(path, width: 100%) = align(center, image(path, width: width))
#let caption(body) = block(above: 0.5em, text(size: 0.85em, fill: luma(90), body))

#let body = [
  == Why decode quantum errors?

  Qubits are noisy. A *quantum code* protects a few _logical_ qubits by spreading them over many _physical_ ones. We cannot read the qubits without disturbing them, so we repeatedly measure *parity checks* on small groups. The checks that change between two rounds form the *syndrome*.

  #plot("../figures/schema.png")
  #caption[A surface code with 25 data qubits (grey dots), one type of error only. An error (red) flips the blue checks around it (stars). A check touched by two errors does not change. The decoder only sees the stars.]

  The *decoder* reads the syndrome and predicts which logical qubits were flipped. A code written $[[n, k, d]]$ stores $k$ logical qubits in $n$ data qubits, and $d$ is the smallest number of errors that can flip a logical qubit without being seen. The surface code above is $[[25, 1, 5]]$. We work with two larger codes @Bravyi_2024: *BB72*, $[[72, 12, 6]]$, and *BB144*, $[[144, 12, 12]]$. Both need *12 binary predictions*.

  == The paper: Cascade

  In a BB code, every check follows the same local pattern on a torus. Gu et al. @gu2026scalableneuraldecoderspractical use this symmetry to build a *convolutional network* that shares its weights across the whole code. On BB144, at 0.1 % noise, they report about 4000 times fewer logical errors than the usual decoder, BP-OSD @PhysRevResearch.2.043423. They train at *0.55 % noise*, where "gradient signal is plentiful", and show no results for other levels. We measured what this choice changes.

  == Our neural decoder

  We rewrote the model after the authors' *released code*, whose block and readout differ from the paper's, and kept their simulator. Shapes: rounds #sym.times sites #sym.times channels.

  #pipeline(
    ([*Syndrome*], [7 #sym.times 72]),
    ([Embedding], [7 #sym.times 72 #sym.times 32]),
    ([*6 residual* \ *blocks*], [7 #sym.times 72 #sym.times 32], true),
    ([Checks to \ data qubits], [6 #sym.times 72 #sym.times 32]),
    ([Pool per \ logical qubit], [6 #sym.times 12 #sym.times 32]),
    ([GRU over \ rounds], [12 #sym.times 32]),
    ([*12 flip* \ *predictions*], [12]),
  )

  #grid(
    columns: (auto, 1fr),
    column-gutter: 1.5em,
    align: horizon,
    block-diagram([One residual block], (
      ([*Conv.* checks #sym.arrow.r qubits], true),
      ([BN], false),
      ([MLP $32 -> 64 -> 32$], false),
      ([*Conv.* qubits #sym.arrow.r checks], true),
      ([BN], false),
      ([MLP $32 -> 64 -> 32$], false),
    ), before-sum: $times gamma$, after-sum: [BN], accent: teal, width: 11em),
    [
      #set text(size: 0.9em)
      #align(center, table(
        columns: (auto, auto, auto),
        align: (left, right, right),
        inset: (x: 0.5em, y: 0.4em),
        table.header[][*Paper*][*Ours*],
        [Channels between blocks], [$H <= 512$], [$H = 32$],
        [Channels inside a block], [$H\/4$], [$2 H$],
        [Number of blocks], [#sym.lt.eq 14], [6],
        [Readout], [mean, MLP], [GRU],
        [Training examples], [266 M], [10 M],
        [Optimiser], [Muon, Lion], [AdamW],
        [Compute], [#sym.lt 100 h, H200], [45 min, T4],
      ))
      Each convolution mixes the 6 neighbours of a site over 2 rounds. Keeping few channels between blocks saves GPU memory. The scale $gamma$ is learned. The GRU reads rounds in order, so their number can vary.
    ],
  )

  == Training in three stages

  #plot("../figures/curriculum.png", width: 90%)

  More noise gives *heavier syndromes*, which are harder to decode: at 0.55 %, BP-OSD fails on 2 % of the lightest quarter and 17 % of the heaviest quarter.

  Gu et al. report that a network trained at high noise from the start can stay at chance level for a long time. Like them, we begin with sparse syndromes, where it quickly beats chance, then raise the noise to its target.

  #colbreak()

  == A stronger baseline

  We report $P_L$, the error rate per logical qubit and per round (lower is better), on simulated circuits with depolarising noise. BB72 runs for 6 rounds unless stated.

  #takeaway[With other settings, BP-OSD makes 27 to 38 times fewer errors at low noise (0.1 to 0.2~%). On BB72 it is then about as accurate as Cascade.]

  #align(center, table(
    columns: 4,
    align: (left, right, right, right),
    table.header[$P_L$ at a noise level of][*0.1 %*][*0.2 %*][*0.3 %*],
    [BP-OSD, paper's settings], [$2.4 dot 10^(-5)$], [$2.8 dot 10^(-4)$], [$1.2 dot 10^(-3)$],
    [Our decoder (0.55 %, seed 0)], [$1.4 dot 10^(-6)$], [$2.1 dot 10^(-5)$], [$1.4 dot 10^(-4)$],
    [Cascade (read off a plot)], [$8 dot 10^(-7)$], [$1.0 dot 10^(-5)$], [$6.6 dot 10^(-5)$],
    [BP-OSD, our settings], [$6.2 dot 10^(-7)$], [$1.0 dot 10^(-5)$], [$5.7 dot 10^(-5)$],
  ))
  #caption[Paper's (our run): product-sum, 30 iterations, order 60. Ours: min-sum, 100 iterations, order 10.]

  == Result 1: train on noisier data

  #takeaway[Even when tested at 0.1 % noise, the decoder trained at 0.1 % makes 8 to 10 times more errors than the one trained at 0.55 %.]
  #grid(
    columns: (0.94fr, 1.05fr),
    inset: (x: 0.3em),
    column-gutter: 0.8em,
    align: bottom,
    image("../figures/training_noise.png", width: 98%),
    image("../figures/heatmap.png", width: 100%),
  )
  #caption[All models have the same size and see the same number of examples. Left: test at 0.1 % noise, with 95 % intervals. Right: every test level. Red frames mark equal training and test noise.]

  The gain stops at about 0.4 %. One possible reason, which we did not test, is that the light syndromes at 0.1 % soon become easy and teach the model little.

  == Result 2: longer yes, larger no

  #takeaway[Without retraining, our decoder handles twice the rounds but not a larger code.]
  #plot("../figures/transfer.png", width: 68%)
  #caption[One model, trained on BB72 with 6 rounds at 0.55 % noise. Points above 99 % failures are left out.]

  == Takeaways & limits

  - One model trained at high noise stays within 2 to 3 times our BP-OSD everywhere.
  - Its error per round barely changes when the experiment lasts twice as long. The same weights also run on BB144, but the predictions there are poor.
  - Our models are small, with two seeds per setting and equal training budgets. Longer training at low noise might reduce the gap. We did not compare speed.

  == References

  #show bibliography: set text(size: 0.54em)
  #references(title: none)
]

// `body` is a variable, main.typ reuses it (w/ `hero`) for the preview
#show: poster.layouts.base.with(..hero, columns: 2)

#body
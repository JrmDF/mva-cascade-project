// ---- theme
#import "@preview/aatts:0.2.0": constants, poster

// ---- partials
#import "partials/helpers.typ": gap, meta
#import "partials/plugins.typ": qr
#import "partials/content.typ": byline, imrad-table, references
#import "partials/displays.typ": quoted
#import "partials/diagrams.typ": flow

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
    #v(-0.7em)
    #set par(justify: false)
    #align(center)[
      #set par(leading: 0.3em)
      #text(size: 0.68em)[Scalable Neural Decoders for Practical \ Fault-Tolerant Quantum Computation] \
      #text(size: 0.46em, weight: "regular", fill: rgb("#0B8F7F"))[What does a neural decoder generalise to?]
    ]
    #v(-0.68em)
    #line(length: 100%, stroke: 9pt + rgb("#36dac4"))
    #v(-1.12em)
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
#show heading.where(level: 2): it => block(above: 0.75em, below: 0.45em, {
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
  #caption[A surface code with 25 data qubits (grey dots), one type of error only. An error (red) flips the blue checks around it (stars). The decoder sees the stars but not the errors. When two errors touch the same check, that check does not change, so only the ends of the chain are visible.]

  The *decoder* reads the syndrome and predicts which logical qubits were flipped. We work with the *BB72* code @Bravyi_2024, which stores 12 logical qubits in 72 data qubits. The surface code above stores 1 in 25. For a neural network, decoding BB72 is a classification problem with *12 binary labels*.

  == The paper: Cascade

  In BB72, every check follows the same local pattern on a torus. Gu et al. @gu2026scalableneuraldecoderspractical use this symmetry to build a *convolutional network* that shares its weights across the whole code. On the larger BB144 code, at 0.1 % noise, they report about 4000 times fewer logical errors than the usual decoder, BP-OSD.

  They train at a *single, high noise level* (0.55 %), where "gradient signal is plentiful", and do not show results for other levels. We measured what this choice changes.

  == Our reimplementation

  #flow(
    columns: 6, width: 6.1em, height: 4em,
    [*Syndrome* \ 7 #sym.times 72], [Embedding], [*6 residual* \ *conv. blocks*], [Pool per \ logical qubit], [GRU \ over time], [*12 flip* \ *predictions*],
  )

  #grid(
    columns: (0.62fr, 1fr),
    column-gutter: 1em,
    [
      We rewrote the model, training and evaluation in PyTorch and kept the authors' circuit simulator. We report $P_L$, the error rate per logical qubit and per round, on simulated circuits with depolarising noise and 6 rounds.
    ],
    table(
      columns: (auto, auto, auto),
      align: (left, right, right),
      inset: (x: 0.35em, y: 0.4em),
      table.header[][*Paper*][*Ours*],
      [Width / depth], [up to 512 / 14], [32 / 6],
      [Examples], [266 million], [10 million],
      [Optimiser], [Muon + Lion], [AdamW],
      [Compute], [up to 100 h (H200)], [45 min (T4)],
    ),
  )

  == Training in three stages

  #plot("../figures/curriculum.png")

  More noise means *heavier syndromes*, and these are harder to decode. At 0.55 % noise, BP-OSD fails on 2 % of the lightest quarter of the syndromes and on 17 % of the heaviest quarter.

  Gu et al. report that a network trained at high noise from the start can stay at chance level for a long time. Like them, we begin with sparse syndromes, where it quickly beats chance, then raise the noise to its target. We spend 100 steps at 0.1 % and 100 steps on the ramp. The other 9,800 steps, 98 % of the training, use the target noise.

  #colbreak()

  == A stronger baseline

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
  #caption[Paper's settings, in our implementation: product-sum, 30 iterations, OSD order 60. Ours: min-sum, 100 iterations, OSD order 10. We did not compare speed.]

  == Result 1: train on noisier data

  #takeaway[Even when tested at 0.1 % noise, the decoder trained at 0.1 % makes 8 to 10 times more errors than the one trained at 0.55 %.]
  #grid(
    columns: (1fr, 1.12fr),
    column-gutter: 0.8em,
    align: bottom,
    image("../figures/training_noise.png", width: 100%),
    image("../figures/heatmap.png", width: 100%),
  )
  #caption[All models have the same size and see the same number of examples. Left: test at 0.1 % noise, with 95 % intervals. Right: every test level. Red frames mark equal training and test noise.]

  The gain stops at about 0.4 to 0.55 %. One possible reason, which we did not test, is that a syndrome at 0.1 % noise has about 16 active checks, against 74 at 0.55 %. Most of these light syndromes soon become easy and teach the model little.

  == Result 2: longer yes, larger no

  #takeaway[Without retraining, the decoder handles twice as many rounds but fails on a code twice as large.]
  #plot("../figures/transfer.png", width: 76%)
  #caption[One model, trained on BB72 with 6 rounds at 0.55 % noise. Points above 99 % failures are left out.]

  == Conclusion

  - A single model trained at high noise works at every level we tested, with 2 to 3 times more errors than our best BP-OSD.
  - Its error per round barely changes when the experiment lasts twice as long. The same weights also run on BB144, but the predictions there are poor.
  - Our models are small and have at most two seeds per setting. All had the same training budget, so longer training at low noise might reduce the gap.

  #show bibliography: set text(size: 0.6em)
  #references(title: none)
]

// `body` is a variable, main.typ reuses it (w/ `hero`) for the preview
#show: poster.layouts.base.with(..hero, columns: 2)

#body
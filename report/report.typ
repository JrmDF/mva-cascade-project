// ---- theme
#import "@preview/aatts:0.2.0": constants, article, scales

// ---- partials
#import "partials/plugins.typ": tree
#import "partials/content.typ": imrad, imrad-table, alpha-table, references
#import "partials/architecture.typ": block-diagram, teal

#show: article.theme.style.with(header: [Deep Learning project 2026-2027 · Jérémy Saura-Del Fabbro])
#set document(
  title: "Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation",
  author: "Jérémy Saura-Del Fabbro",
  date: auto,
)
#show ref: set text(lang: "en") // optionnel si besoin
#set ref(supplement: it => {
  if it.func() == figure and it.kind == image {
    "Fig."
  } else {
    it.supplement
  }
})

#set math.equation(numbering: "(1)", supplement: "Eq.")

// ============================================================
// Header
// ============================================================

#let hero = (
  title: [
    Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation
  ],
  subtitle: [
    What does a neural decoder generalise to?
  ],
  meta-top: context text(size: scales().font.sm, fill: constants.palette.grey.medium)[
    Master MVA, ENS Paris-Saclay | Deep Learning project 2026-2027
  ],
  authors: [
    #text(weight: "semibold")[Jérémy Saura-Del Fabbro] \
    #context text(size: scales().font.sm, fill: constants.palette.grey.medium)[
      jeremy.saura\@ens-paris-saclay.fr
    ]
  ],
  abstract: [
    We rarely read a scientific article from its first word to its last. Researchers look for the question, the answer, and the evidence, and they expect to find each in common places. The IMRaD structure of Introduction, Methods, Results, and Discussion fixes those places structurally. It is abstract enough to be applied across disciplines. In this short paper, we condense the advice of two writing handbooks and three studies of scientific writing into one question and a small set of moves per section, and we illustrate the Results section with a worked example from a study of language models. Each section answers exactly one question of the reader: why the work matters, how it was done, what it found, and what that means. A writer can check a draft against these four questions paragraph by paragraph, and the same scheme carries over to a talk, a poster, and a thesis.
  ],
)


// ============================================================
// Sections
// ============================================================

#let introduction(work) = [
  
  Quantum computers promise to outperform classical ones on certain problems, such as finding the prime factors of a large integer. However, they suffer from physical noise, which prevents algorithms from running properly. Quantum error correction (QEC) is therefore necessary to perform logical operations at low error rates.

  A QEC code, denoted $[[n, k, d]]$, encodes $k$ logical qubits into $n$ physical ones, protecting against errors up to weight $floor((d-1)/2)$, where $d$ is the code distance. As we cannot read the qubits without disturbing them, we retrieve error information by repeatedly measuring parity checks on small groups of qubits. If an error occurs on a data qubit, it can flip the parity of the checks it belongs to. The checks that change between two rounds then form the syndrome, which the decoder reads to predict whether each logical qubit was flipped.

  In practice, a decoder needs to be both accurate and fast enough to correct errors in real time. Belief propagation (BP) is fast but often fails to converge on quantum codes @poulin2008iterativedecodingsparsequantum. Adding ordered statistics decoding (BP+OSD) @PhysRevResearch.2.043423 improves its accuracy, but at a significant computational cost.

  That is why #cite(<gu2026scalableneuraldecoderspractical>, form:"prose", style: "apa")~@gu2026scalableneuraldecoderspractical propose to use a neural decoder to simultaneously overcome these two limits. They introduce _Cascade_, a convolutional neural network decoder, that exploits the geometric regularity of QEC codes. They train it at a single high noise level and show that it remains accurate on bivariate bicycle (BB) codes @Bravyi_2024 at lower physical error rates, which it was not trained for.

  However, they report only one training noise level for BB codes, and never test the decoder above it. We do not know how much this choice matters, or how the decoder behaves in other conditions. Hence our question: _what does a neural decoder generalise to?_
  
  To answer it, we train small models based on the authors' released code at six error rates on the $[[72, 12, 6]]$ code (BB72), and compare them with BP+OSD. Even when tested at 0.1 % noise, the models trained at 0.1 % make 8 to 10 times more errors than those trained at 0.55 %. We also test our decoder, without retraining, in two new settings. Its error per round barely changes when the experiment lasts twice as long, but its predictions are poor on the larger $[[144, 12, 12]]$ code (BB144).

]

#let decoding(work, float: true) = [

  BB codes @Bravyi_2024 are quantum low-density parity check (LDPC) codes @PRXQuantum.2.040101 featuring a combination of high encoding rates and large distances. They are built on a $ZZ_l times ZZ_m$ torus, where each site holds two data qubits, one $X$ check and one $Z$ check. The checks correspond to the stabilizers of the code whose connectivities are defined by polynomials over the torus. As the checks of the BB codes have the same neighbourhoods up to a translation on the torus, the code exhibits a translation symmetry which enables weight-sharing across the code.

  #figure(
  image("../figures/bb72.png", width: 85%),
  caption: [The BB72 code on a torus. The lines link one X check to its six data qubits: four neighbours and two distant ones. Every X check follows the same pattern, and Z checks a mirrored one.],
  ) <fig-bb72>

  For example, the BB72 code encodes 12 logical qubits in 72 data qubits tiled on a $ZZ_6 times ZZ_6$ torus. It has 72 checks (36 $X$-type and 36 $Z$-type stabilizers), each connected to 6 data qubits (see @fig-bb72).

  To measure the error suppression of a QEC code, we simulate a _memory experiment_, in which logical qubits are stored over time under physical noise. For this purpose, the logical qubits are initialised in a known logical state and go through $R$ rounds of check measurements to obtain the syndrome. At the end, a noiseless measurement of the data qubits reveals the final logical state.
  
  To replicate the noise, we use a circuit-level depolarising noise model: every gate, idle step, reset and check measurement of the circuit fails with probability $p$, called the physical error rate. A failed gate or idle step applies a random Pauli error to its qubits, and a failed reset or measurement flips its result. The weight of the syndrome, i.e. the number of checks that change, grows with $p$: on average, about 16 at 0.1 % against 73 at 0.55 %.

  The learning problem is then the following (see @fig-decoding). The neural decoder takes as input the syndrome, a $7 times 72$ binary table (6 rounds and the final measurement, 72 checks) where 1 indicates a detection event. It outputs a 12-bit vector indicating for each logical qubit whether it was flipped.  This is therefore a multi-label binary classification, and the true labels come from comparing the final logical state with the initial one.

  #figure(
  image("../figures/schema.png", width: 85%),
  placement: bottom,
  scope: "parent",
  caption: [The decoding problem, drawn on a small surface code with one type of error. Errors (red) flip the checks around them, and the checks that change between two rounds (blue stars) form the syndrome. The decoder only sees the stars, and predicts whether the logical qubit was flipped.],
) <fig-decoding>

  We consider that an experiment fails if at least one of the 12 predictions is wrong, which gives the block error rate $P_"block"$. This probability is converted into an error rate per logical qubit and per round $P_L$, which is the main metric of our experiments.

  $ P_L = 1/2 (1 - (2 (1 - P_"block")^(1\/k) - 1)^(1\/R)) $ <eq-pl>

] 

#let methods(work, float: true) = [
  
== Model

  #figure(
  grid(
    columns: (auto, auto),
    column-gutter: 3em,
    align: horizon,
    block-diagram([One residual block], (
      ([*Conv.* checks #sym.arrow.r qubits], true),
      ([BN], false),
      ([MLP $H -> 2H -> H$], false),
      ([*Conv.* qubits #sym.arrow.r checks], true),
      ([BN], false),
      ([MLP $H -> 2H -> H$], false),
    ), before-sum: $times gamma$, after-sum: [BN], accent: teal, width: 12em),
    table(
      columns: 3,
      align: (left, right, right),
      table.header[][Paper][Ours],
      [Channels between blocks, $H$], [#sym.lt.eq 512], [32],
      [Channels inside a block], [$H\/4$], [$2 H$],
      [Number of blocks, $L$], [#sym.lt.eq 14], [6],
      [Parameters (largest model)], [#sym.approx 7 M#super[a]], [0.38 M],
      [Readout], [mean, MLP], [GRU],
      [Training examples], [266 M], [10 M],
      [Optimiser], [Muon, Lion], [AdamW],
      [Compute], [#sym.lt 100 h, H200], [45 min, T4],
    ),
  ),
  kind: image,
  placement: top,
  scope: "parent",
  caption: [Left: one of the $L$ residual blocks of our decoder. BN is batch normalisation, $gamma$ a learned scale and $H$ the number of channels. Right: differences between the model of the paper and ours. #super[a]Our estimate for $H = 512$ and $L = 14$, from the size per block given by the authors.],
  ) <fig-model>

  _Cascade_ is designed following three principles. First, errors produce spatially localized syndrome patterns that can be progressively resolved by layers of local processing, this is _locality_. Second, the same decoding rules should apply everywhere since the local structures are indentical, this is _translation equivariance_. Third, information arriving from different directions carries distinct meaning, this is _anisotropy_.

  That is why #cite(<gu2026scalableneuraldecoderspractical>, form:"prose", style: "apa")~@gu2026scalableneuraldecoderspractical propose a model based on convolutional operations that simultaneously satisfy these properties. The model used in the work slightly differs from the description of the paper but is based on the recommandations of the authors' released code @gu2026cascade_repo.

  The model starts by embedding the syndrome into a $H$-dimension representation at each location. They are then processed through $L$ residual blocks performing convolutional operations, firstly from checks to qubits, secondly from qubits to checks (see left @fig-model). These convolutions allow to add the messages of the 6 neighbours of a site over 2 rounds. The weights only depend on the direction, not the position. At the end of the $L$ block, the information is on the checks so a final convolution is applied to transfer it to the data qubits. After summing the vectors over each logical's support, a GRU finally reads the rounds in order and summarises them into a single vector per logical qubit, from which a linear layer predicts whether it was flipped. The same weights are used for every logical qubit and every round, so the number of rounds can vary. The parameters used in this work are reported on @fig-model.

== Training

  The training data is generated on-the-fly using _Stim_~@Gidney_2021, to simulate memory experiments with $R=d=6$ rounds of syndrome extraction. We compute the loss on the 12 outputs with binary cross-entropy and optimize the training using AdamW @loshchilov2019decoupledweightdecayregularization with a $3 times 10^(-3)$ peak learning rate. The training starts with a linear warmup and then follows a cosine scheduling down to 10% of its peak value. We also employ gradient clipping and maintain an exponential moving average (EMA) of model weights with decay rate $beta = 0.999$.

  Because starting training at high noise level may hinder learning, we use a three-stage curriculum as proposed in @gu2026scalableneuraldecoderspractical. First, the model trains at low noise level $p_"start" = 0.1%$ where it only sees low-weight syndromes which are easier to decode (1% of total training examples). Second, we linearly anneal the noise level from $p_"start"$ to the target $p_"target"$ over a fixed number of examples (1% again). Third, we continue training at the target noise level $p_"target"$ until convergence.

  We trained two seeds for each error rate $p_"target" in [0.1, 0.2, 0.3, 0.4, 0.55, 0.7]%$, making a total of twelve trained models. They all share the same architecture with the same number of parameters, and have all seen the same number of training examples ($10^4$ steps with 1024 examples per step).

== Evaluation

  To evaluate the models, each of them is tested on the same six error rates using the on-the-fly generated data. We stop the evaluation after 400 failures of after $10^9$ shots, which allows to reach the 95% Wilson's score. To evaluate the transfer capability, in time and distance, of the models, we test them on the BB72 code on $R=12$ rounds, and on the BB144 code on $R=6$ and $R=12$ rounds. Finally, we use BP+OSD @PhysRevResearch.2.043423 as a point of comparison with our models, using the settings of the paper (product-sum, 30 iterations, order 60) @gu2026scalableneuraldecoderspractical and ours (min-sum, 100 iterations, order 10).

]

// `figure-width` of the EGA plot, the table floats as in `methods`
#let results(work, figure-width: 70%, float: true) = [
  
]

#let conclusion(work) = [
  
]


// ============================================================
// Body
// ============================================================

// the part that fits on the first page, main.typ shows it in the preview
#let first-page = [
  = Introduction

  #introduction("paper")
]

#let body = [
  #first-page

  = Decoding as a learning task

  #decoding("paper")

  = Methods

  #methods("paper")

  = Results

  #results("paper")

  = Discussion and outlook

  #conclusion("paper")

  #references(title: [References])
]

#show: article.layouts.base.with(..hero)

#body

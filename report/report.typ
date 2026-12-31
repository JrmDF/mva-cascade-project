// ---- theme
#import "@preview/aatts:0.2.0": constants, article, scales

// ---- partials
#import "partials/plugins.typ": tree
#import "partials/content.typ": imrad, imrad-table, alpha-table, references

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

  A QEC code, denoted $[[n, k, d]]$, encodes $k$ logical qubits into $n$ physical ones, protecting against errors up to weight $floor((d-1)/2)$, where $d$ is the code distance. As we cannot read the qubits without disturbing them, we retrieve error information by repeatedly measuring parity checks on small groups of qubits. If an error occur on a data qubit, it can flip the parity of the checks it belongs to. The checks that change between two rounds then form the syndrome, which the decoder reads to predict whether each logical qubit was flipped.

  In practice, a decoder needs to be both accurate and fast enough to correct errors in real time. Belief propagation (BP) is fast but often fails to converge on quantum codes @poulin2008iterativedecodingsparsequantum. Adding ordered statistics decoding (BP+OSD) @PhysRevResearch.2.043423 improves its accuracy, but at a significant computational cost.

  That is why #cite(<gu2026scalableneuraldecoderspractical>, form:"prose", style: "apa")~@gu2026scalableneuraldecoderspractical propose to use a neural decoder to simultaneously overcome these two limits. They introduce _Cascade_, a convolutional neural network decoder, that exploits the geometric regularity of QEC codes. They train it at a single high noise level and show that it remains accurate on bivariate bicycle (BB) codes @Bravyi_2024 at lower physical error rates, which it was not trained for.

  However, they report only one training noise level for BB codes, and never test the decoder above it. We do not know how much this choice matters, or how the decoder behaves in other conditions. Hence our question: _what does a neural decoder generalise to?_
  
  To answer it, we train small models based on the authors' released code at six error rates on the $[[72, 12, 6]]$ code (BB72), and compare them with BP+OSD. Even when tested at 0.1 % noise, the models trained at 0.1 % make 8 to 10 times more errors than those trained at 0.55 %. We also test our decoder, without retraining, in two new settings. Its error per round barely changes when the experiment lasts twice as long, but its predictions are poor on the larger $[[144, 12, 12]]$ code (BB144).

]

#let decoding(work, float: true) = [

  BB codes are quantum low-density parity check (LDPC) codes, i.e codes that feature a combination of high encoding rates and large distances, constructed on a $ZZ_l times ZZ_m$ torus. Its checks corresponds to its stabilizers ($X$ and $Z$-type) whose connectivities are defined by polynomials over the torus. As the checks of the BB codes have the same neighborhoods up to a translation on the torus, it exhibits a translation symmetry which enables weight-sharing across the code.

  #figure(
  image("../figures/bb72.png", width: 100%),
  caption: [The BB72 code on a torus. The lines link one X check to its six data qubits: four neighbours and two distant ones. Every X check follows the same pattern, and Z checks a mirrored one.],
) <fig-bb72>

  For example, the BB72 code encodes 12 logical qubits in 72 data qubits tiled on a $ZZ_6 times ZZ_6$ torus. It consists of 72 checks (36 $X$-type and 36 $Z$-type stabilizers), each of wich is connected to 6 data qubits (see @fig-bb72).

  To measure the error suppression of a QEC code, we perform a _memory experiment_ which simulates the storage of a logical qubit over time when suffering from physical noise. For this purpose, the logical qubit is initialized in a logical state and then go through $R=d$ rounds of stabilizer measurements to obtain a syndrome. To replicate the noise, we use a circuit-level depolarizing noise model which involves applying a $X$, $Y$ or $Z$ gate, with probability $p/3$, for each idle qubit, gate and measurement of the circuit. $p$ is called the physical error rate and is related to the weight of the syndrome (number of detection events). For example, at $p=0.1%$, around 16 checks are triggered, against 73 at $0.55%$. At the end of the $R$ rounds, a perfect (without noise) projective measurement of the data qubits is made to identify the state of the logical qubit.

  Finally, the learning problem can be summarized as follow. The neural decoder takes as input the syndrome, a $72 times 6$ binary table (72 checks, 6 rounds + final measurement) where 1 indicates a detection event. It outputs a 12 bits vectors indicating for each logical qubit if it has been flipped or not. It therefore corresponds to a multi-label binary classification where the true label is the result of the final measurement.

  We consider that an experiment fails if at the end, one of the 12 predictions is wrong, which gives the block error rate $P_"block"$. This probability is then expressed as an error rate per logical qubit and per round $P_L$ @eq-pl, which is the key metric of our experiments.

  $ P_L = 1/2 (1 - (2 (1 - P_"block")^(1\/k) - 1)^(1\/R)) $ <eq-pl>

] 

#let methods(work, float: true) = [
  
== Model 

== Training

== Evaluation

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

  = Decoding as a learning problem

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

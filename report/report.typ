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

  A QEC code, denoted $[[n, k, d]]$, protects $k$ logical qubits by spreading them over $n$ physical ones. Its distance $d$ is the smallest number of physical errors that can flip a logical qubit without being seen. As we cannot read the qubits without disturbing them, we retrieve error information by repeatedly measuring parity checks on small groups of qubits. If an error occur on a data qubit, it can flip the parity of the checks it belongs to. The checks that change between two rounds then form the syndrome, which the decoder reads to predict whether each logical qubit was flipped.

  In practice, a decoder needs to be both accurate and fast enough to correct errors in real time. Belief propagation (BP) is fast but often fails to converge on quantum codes @poulin2008iterativedecodingsparsequantum. Adding ordered statistics decoding (BP+OSD) @PhysRevResearch.2.043423 improves its accuracy, but at a significant computational cost.

  That is why #cite(<gu2026scalableneuraldecoderspractical>, form:"prose", style: "apa")~@gu2026scalableneuraldecoderspractical propose to use a neural decoder to simultaneously overcome these two limits. They introduce _Cascade_, a convolutional neural network decoder, that exploits the geometric regularity of QEC codes. They train it at a single high noise level and show that it remains accurate on bivariate bicycle (BB) codes @Bravyi_2024 at lower physical error rates, which it was not trained for.

  However, they report only one training noise level for BB codes, and never test the decoder above it. We do not know how much this choice matters, or how the decoder behaves in other conditions. Hence our question: _what does a neural decoder generalise to?_
  
  To answer it, we train small models based on the authors' released code at six error rates on the $[[72, 12, 6]]$ code (BB72), and compare them with BP+OSD. Even when tested at 0.1 % noise, the models trained at 0.1 % make 8 to 10 times more errors than those trained at 0.55 %. We also test our decoder, without retraining, in two new settings. Its error per round barely changes when the experiment lasts twice as long, but its predictions are poor on the larger $[[144, 12, 12]]$ code (BB144).

]

// the tree (across both columns) and the table float by default, `float: false` keeps them in the flow
#let methods(work, float: true) = [
  
== The problem

#lorem(20)

== Our work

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

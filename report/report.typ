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
  
  Quantum computing promises to overcome classical computers on certain problems
  such as finding the prime factors of a large composite integer. However, quantum computers suffer from inherent physical noise which prevents the algorithms to run properly and thus to reach a quantum advantage. That is why quantum error correction (QEC) is necessary to have a fault-tolerant quantum computer which can perform logical transformations at low logical error rates.

  A QEC code, denoted $[[n, k, d]]$, protects $k$ logical qubits by spreading them over $n$ physical ones. As we cannot read the qubits without disturbing them, we retrieve error information by repeatedly measuring parity checks on small groups over multiple rounds. More precisely, the parity of each check will potentially be flipped when the physical qubits, whose are associated to it, suffer from errors. The checks that change between two rounds then form the syndrome which will be read by the decoder to predict if a logical qubit flipped or not.

  In practice, a decoder needs to be both accurate and fast in order to interpret syndrome measurements and perform correction in real time. However, actual classical decoders do not meet both of these conditions: either they have convergence issues @poulin2008iterativedecodingsparsequantum, or they are too slow for practical fault-tolerant quantum computation @PhysRevResearch.2.043423.

  That is why #cite(<gu2026scalableneuraldecoderspractical>, form:"prose", style: "apa")~@gu2026scalableneuraldecoderspractical propose to use a neural decoder to simultaneously overcome these two limits. They introduce _Cascade_, a convolutional neural network decoder, that exploits the geometric regularity of QEC codes. In particular, they show that by training their model at a single high noise level, the decoder achieves remarkable error suppresion on bivariate bicycle (BB) codes @Bravyi_2024 accross physical error rates it was not trained for.

  Nevertheless, they only show results where the error rate at test time is always smaller than the error rate at training time, without showing how the decoder behaves in the opposite case. Therefore, in this work we want to explore if _Cascade_ can decode accuratly in situations it has not experienced before, i.e we want to answer the question: What does a neural decoder generalise to?
  
  For this purpose, we train models, based on the authors' released code, at different error rates on the $[[72, 12, 6]]$ bivariate bicycle code (BB72) and compare its performance with BP+OSD @PhysRevResearch.2.043423, the state-of-the-art classical decoder for qLDCP codes @Panteleev_2022. We show then that neural decoders trained at lower error rates, which do not see complex heavier syndromes during training, perform worse at error correction that models trained at higher error rates. Besides, we investigate the ability of the neural decoder to perform error correction on larger code. We thus show that the performance of our best BB72 decoder drops when tested on the larger $[[144, 12, 12]]$ bivariate bicycle code (BB144).

]

// the tree (across both columns) and the table float by default, `float: false` keeps them in the flow
#let methods(work, float: true) = [
  
== The problem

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

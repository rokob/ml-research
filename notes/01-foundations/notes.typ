#import "@preview/ctheorems:1.1.3": *
#show: thmrules

#set page(numbering: "1")

#set heading(numbering: "1.1.a")

#let exercise = thmbox("exercise", "Exercise", inset: 0em)
#let solution = thmproof("solution", "Solution", inset: 0em)

#let assignment = thmbox("assignment", "Assignment", inset: 0em)


= Foundations

#include "part1.typ"
#include "part2.typ"
#include "part3.typ"

#pagebreak()
= Appendix

#include "vectorcalc.typ"

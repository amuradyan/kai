# Prompting in natural language

The user should be able to prompt in natural language. The idea is for a user to explain the program in natural language, or at least be able to, and resort to formal notation where needed.

What we say now:

> Take g(x) to be (x times 4) minus 3. Take f(x, y) to be (y times y) minus x. Please compute f(52 minus g(16), g(18)).

What we should be able to say:

> Consider two operations. The first operation, which we will call g, multiplies its input by four and then subtracts three. The second operation, which we will call f, takes two inputs, squares the second input, and then subtracts the first input from that square. Now compute f with the following inputs: the first input is fifty-two minus the result of applying g to sixteen, and the second input is the result of applying g to eighteen.

Both should give the same program. So should anything in between: prose with a formula where the formula is clearer.

Order: first we make sure we can do branches and loops, then we tune it to understand and operate on natural language (our colleague, 2026-12-12).

Update (our colleague, 2026-12-13): prompts must not be technical, mathematical or programming-like only. About 30% of the programs, in training and in tests, come in two wordings, the formal one and a natural one, so we can see how the model does on both. This now goes into the branches and loops run.

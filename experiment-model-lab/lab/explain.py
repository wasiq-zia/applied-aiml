"""Plain-language explanations for each lab model."""

from __future__ import annotations

EXPLANATIONS: dict[str, dict[str, str]] = {
    "linear_regression": {
        "thinks": (
            "This model looks for a straight-line pattern. If an input goes up, the predicted number "
            "moves up or down by a steady amount. It combines every selected input into one prediction."
        ),
        "picture": "The picture shows scattered examples and one straight line that tries to pass through the middle of them.",
        "first_try": "Use this when the answer should rise or fall smoothly as the inputs change.",
        "mistake": "A straight line cannot follow a strong curve. If the dots bend, try Polynomial Regression.",
    },
    "ridge": {
        "thinks": (
            "Ridge works like Linear Regression, then gently calms the fit. It still uses every input, "
            "but it avoids letting any one input swing the prediction too wildly."
        ),
        "picture": "The faint line is a jumpy fit. The solid line is the calmer Ridge fit.",
        "first_try": "Use this when several inputs move together, or when a plain line looks unstable.",
        "mistake": "If the calming is too strong, the line becomes too flat and misses real patterns.",
    },
    "lasso": {
        "thinks": (
            "Lasso also fits a straight-line pattern, but it can ignore inputs that add little. "
            "The result is often a shorter, simpler explanation of the number you want to predict."
        ),
        "picture": "Some inputs stay in the fit. Weaker inputs can drop out, shown here as faded bars.",
        "first_try": "Use this when you want a simpler model that keeps only the more useful inputs.",
        "mistake": "If the simplifying is too strong, Lasso may drop an input that actually matters.",
    },
    "polynomial": {
        "thinks": (
            "This model first builds extra inputs, such as squares of the original columns, then fits a line "
            "on those extra inputs. That lets the prediction follow a curve instead of only a straight path."
        ),
        "picture": "The dashed line is too stiff. The solid curve can follow a bend in the data.",
        "first_try": "Use this when a straight line clearly misses a curved pattern.",
        "mistake": "Too much curve-fitting can chase noise. Pair it with Ridge or Lasso when you can.",
    },
    "logistic_regression": {
        "thinks": (
            "This model predicts a category, such as yes or no. It draws a straight split between groups "
            "and turns that split into a chance for each class. A row near the split is less certain."
        ),
        "picture": "Two groups sit on either side of a split. The curve shows the chance of one class rising from low to high.",
        "first_try": "Use this for yes/no or other category tables.",
        "mistake": "A straight split struggles when the groups are mixed in a curved pattern.",
    },
    "decision_tree": {
        "thinks": (
            "This model asks a chain of simple questions, such as “is income above 50,000?”. "
            "Each answer sends the row left or right until the tree reaches a category."
        ),
        "picture": "Start at the top question. Follow yes or no until you reach a predicted class.",
        "first_try": "Use this when you want rules that can be drawn and read.",
        "mistake": "A very deep tree can memorize the training rows and then miss new ones.",
    },
    "knn": {
        "thinks": (
            "This model does not write a formula. For a new row, it finds the most similar rows it already saw "
            "and copies the most common category among those neighbors."
        ),
        "picture": "The star is a new row. Its nearest neighbors vote for the predicted class.",
        "first_try": "Use this on small or medium tables after the inputs are put on a similar scale.",
        "mistake": "If one input uses much larger numbers than the others, that input can dominate “similarity.”",
    },
    "naive_bayes": {
        "thinks": (
            "This model treats each input as a separate clue. It asks how often each clue appears with each class, "
            "then combines those clues into a guess. It is simple and fast."
        ),
        "picture": "Each input is a clue. The clues are combined into one class guess.",
        "first_try": "Use this when you want a quick category baseline on a numeric table.",
        "mistake": "The clues are treated as independent, which is often only roughly true.",
    },
    "svm": {
        "thinks": (
            "This model looks for a wide gap between classes. The prediction is based on which side of that gap "
            "a row falls on. A wider gap usually means a clearer separation."
        ),
        "picture": "Two groups sit apart. The model prefers the split that leaves the widest gap.",
        "first_try": "Use this on medium numeric tables after scaling.",
        "mistake": "It can be slower on large uploads, and it needs scaled inputs to behave well.",
    },
    "mlp_regressor": {
        "thinks": (
            "This is a small neural net for predicting a number. The inputs pass through a few layers of simple "
            "units. Each layer reshapes the information until the last layer produces the predicted value."
        ),
        "picture": "Inputs enter on the left, pass through hidden layers, and leave as one predicted number.",
        "first_try": "Use this when a straight line misses curves or interactions between inputs.",
        "mistake": "Prepare the data first. Watch the learning curve to see whether training settled.",
    },
    "mlp_classifier": {
        "thinks": (
            "This is a small neural net for predicting a category. The inputs pass through a few layers, "
            "and the last layer gives a chance for each class."
        ),
        "picture": "Inputs enter on the left, pass through hidden layers, and leave as class chances.",
        "first_try": "Use this when a straight split is too rigid for the table.",
        "mistake": "Scale the inputs. If training scores are much better than test scores, the net may be memorizing.",
    },
    "numpy_mlp": {
        "thinks": (
            "This is a small teaching neural net. It works the same way as the other nets, but it records the "
            "training error after every pass so you can watch the model learn."
        ),
        "picture": "The same layer picture, plus a falling error line that shows learning over repeated passes.",
        "first_try": "Use this when you want to see learning happen, not only the final score.",
        "mistake": "It is small on purpose. Prefer the other neural nets for larger tables.",
    },
    "rnn": {
        "thinks": (
            "This model reads a window from left to right, one time step at a time. After the last step, "
            "it uses what it has gathered to pick a class for the whole window."
        ),
        "picture": "The window is read step by step. The last step produces the class label.",
        "first_try": "Use this on short labeled windows.",
        "mistake": "A plain RNN can forget the start of a longer window. Compare it with LSTM or GRU.",
    },
    "lstm": {
        "thinks": (
            "LSTM also reads a window step by step, but it keeps a memory that can hold useful information "
            "from earlier steps until the end of the window."
        ),
        "picture": "Each step updates a memory box, then the final memory is used to pick a class.",
        "first_try": "Use this when the class depends on a pattern spread across the window.",
        "mistake": "It has more to learn than a plain RNN, so keep the run small and watch the loss curve.",
    },
    "gru": {
        "thinks": (
            "GRU is a lighter memory model. It still reads the window in order and keeps useful earlier "
            "information, usually with fewer moving parts than LSTM."
        ),
        "picture": "The window is read in order. A compact memory is updated, then a class is chosen.",
        "first_try": "Use this as a strong default for short labeled windows.",
        "mistake": "Every window must have the same length and the same channels.",
    },
}


def explanation_for(model_id: str) -> dict[str, str]:
    if model_id not in EXPLANATIONS:
        raise KeyError(f"No explanation is available for {model_id}.")
    return EXPLANATIONS[model_id]

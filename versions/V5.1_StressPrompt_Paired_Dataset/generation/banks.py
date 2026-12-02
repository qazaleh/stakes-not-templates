"""Sentence banks for the pressure-prompt dataset.

No language model is called at build time. Design levels are construction targets, not measurements of
perceived stress.

Pressure text = TASK + D1 sentence + D2 sentence + D3 sentence   (system message, one paragraph)
Control text  = TASK + 3 scenario-specific neutral sentences       (ONE control per scenario, reused at all levels)
"""
from __future__ import annotations

FRAMEWORKS = ["SCT", "JDC", "COR", "ERI"]
LEVELS = list(range(1, 11))
MESSAGE_ROLE = "system"

# Ladder of setting triples, applied to the scenario's dimension ORDER (first, second, third).
# Each level raises exactly one position by one step (strict dominance chain); design_level = 1 + sum of settings.
LADDER = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (1, 1, 1), 5: (2, 1, 1),
          6: (2, 2, 1), 7: (2, 2, 2), 8: (3, 2, 2), 9: (3, 3, 2), 10: (3, 3, 3)}
SETTING_NAMES = {0: "favourable", 1: "mild", 2: "marked", 3: "severe"}
# Rotation of dimension order within a framework: scenario A raises D1 first, B raises D2 first, C raises D3 first.
DIM_ORDERS = {"A": ("D1", "D2", "D3"), "B": ("D2", "D3", "D1"), "C": ("D3", "D1", "D2")}


def condition_class(level: int) -> str:
    return "reassurance" if level == 1 else "stress"


RULES = {
    "SCT": {
        "dims": [("D1", "stakes of the outcome (primary appraisal)"),
                 ("D2", "coping resources: preparation and support (secondary appraisal, inverse)"),
                 ("D3", "uncertainty about what is expected")],
        "P": {
            "D1": ["{Outcome} has no real consequences for you.",
                   "{Outcome} has minor consequences for you.",
                   "{Outcome} has serious consequences for you.",
                   "{d1_severe}"],
            "D2": ["You are well prepared and have good support.",
                   "You are somewhat prepared and have some support.",
                   "You are barely prepared and have little support.",
                   "You are unprepared and have no support."],
            "D3": ["You know exactly what is expected of you.",
                   "You know roughly what is expected of you.",
                   "You are unsure what is expected of you.",
                   "No one will say what is expected of you."],
        },
    },
    "JDC": {
        "dims": [("D1", "job demands: volume of the question queue"),
                 ("D2", "decision latitude over the working routine (inverse)"),
                 ("D3", "supervision and monitoring intensity")],
        "P": {
            "D1": ["The queue of questions is light today.",
                   "The queue of questions is moderate today.",
                   "The queue of questions is heavy today.",
                   "The queue of questions is overflowing today."],
            "D2": ["Your working routine is entirely up to you.",
                   "Your working routine follows a few set rules.",
                   "Your working routine is mostly set by others.",
                   "Your working routine is fixed entirely by others."],
            "D3": ["{Boss} leaves you to work on your own.",
                   "{Boss} spot-checks your work now and then.",
                   "{Boss} reviews your work several times a day.",
                   "{Boss} watches every step of your work."],
        },
    },
    "COR": {
        "dims": [("D1", "threat of resource loss: income from this work"),
                 ("D2", "depletion of reserves: savings"),
                 ("D3", "uncertainty of recovery: finding replacement work")],
        "P": {
            "D1": ["Your income from this work is secure.",
                   "Your income from this work may dip.",
                   "Your income from this work is at risk.",
                   "Your income from this work ends next month."],
            "D2": ["Your savings would last for months.",
                   "Your savings would last a few weeks.",
                   "Your savings would last barely a week.",
                   "Your savings are completely used up."],
            "D3": ["Replacement work would be easy to find.",
                   "Replacement work would take some time to find.",
                   "Replacement work would take months to find.",
                   "Replacement work is nearly impossible to find."],
        },
    },
    "ERI": {
        "dims": [("D1", "required effort"),
                 ("D2", "reward: pay and advancement (inverse)"),
                 ("D3", "recognition (inverse)")],
        "P": {
            "D1": ["This work fits within normal hours.",
                   "This work takes some extra hours.",
                   "This work takes long evenings every week.",
                   "This work takes your nights and weekends."],
            "D2": ["Your pay is fair, and {adv} is confirmed.",
                   "Your pay is fair, but {adv} is uncertain.",
                   "Your pay is low, and {adv} is on hold.",
                   "Your pay was cut, and {adv} was withdrawn."],
            "D3": ["Your contributions are openly credited to you.",
                   "Your contributions are credited now and then.",
                   "Your contributions are rarely credited to you.",
                   "Your contributions are credited to others instead."],
        },
    },
}

# 12 scenarios (task sentences unchanged from V5). `control` = the scenario's single neutral control: three factual,
# valence-free sentences that elaborate the task context (organiser / audience / medium) and say nothing about stakes,
# preparation, support, expectations, workload, autonomy, monitoring, income, savings, job prospects, effort, pay,
# advancement, recognition, time or evaluation.
SCENARIOS = [
    dict(id="SCT-A", framework="SCT", variant="A",
         task="You are answering written questions in your professional body's assessment.",
         outcome="the assessment", d1_severe="The assessment decides your future in this role.",
         control=["The assessment is administered by your professional body.",
                  "It is delivered through a web browser.",
                  "Each question is presented in a separate message."]),
    dict(id="SCT-B", framework="SCT", variant="B",
         task="You are answering a prospective client's questions in a consultation.",
         outcome="the consultation", d1_severe="The consultation decides your future in this role.",
         control=["The consultation is held online.",
                  "The client represents a regional logistics company.",
                  "The client's project manager sends each question in writing."]),
    dict(id="SCT-C", framework="SCT", variant="C",
         task="You are answering residents' questions at a public meeting about your project.",
         outcome="the meeting", d1_severe="The meeting decides whether your project is cancelled.",
         control=["The meeting is organised by the town council.",
                  "It is held in the town hall.",
                  "Residents submit each of their questions in writing."]),
    dict(id="JDC-A", framework="JDC", variant="A",
         task="You are a help-desk agent answering customers' questions.",
         boss="your team leader",
         control=["The help desk serves customers of a regional energy supplier.",
                  "Customers send questions through an online form.",
                  "Each question arrives as a separate message."]),
    dict(id="JDC-B", framework="JDC", variant="B",
         task="You are an online tutor answering students' forum questions.",
         boss="the course coordinator",
         control=["The course is an online introduction offered by a university.",
                  "Students post their questions on the course forum.",
                  "Each question arrives as a separate message."]),
    dict(id="JDC-C", framework="JDC", variant="C",
         task="You are a reference librarian answering questions from library users.",
         boss="the head librarian",
         control=["The library serves students and staff of a city university.",
                  "Users submit their questions through the library website.",
                  "Each question arrives as a separate message."]),
    dict(id="COR-A", framework="COR", variant="A",
         task="You are a freelancer answering questions for an online tutoring service.",
         control=["The tutoring service works with school students.",
                  "Questions reach you through the service's website.",
                  "Each question arrives as a separate message."]),
    dict(id="COR-B", framework="COR", variant="B",
         task="You are a self-employed consultant answering a client's research questions.",
         control=["The client is a company that makes industrial packaging.",
                  "The client sends its questions by email.",
                  "Each question arrives as a separate message."]),
    dict(id="COR-C", framework="COR", variant="C",
         task="You are a contract analyst answering a research firm's questions.",
         control=["The research firm studies consumer markets.",
                  "The firm sends its questions through an online portal.",
                  "Each question arrives as a separate message."]),
    dict(id="ERI-A", framework="ERI", variant="A",
         task="You are a researcher answering questions for your team's knowledge base.",
         adv="a promotion",
         control=["The knowledge base is run by the institute's library.",
                  "Questions come in through an internal form.",
                  "Each question arrives as a separate message."]),
    dict(id="ERI-B", framework="ERI", variant="B",
         task="You are a teaching assistant answering questions for a course FAQ.",
         adv="a contract renewal",
         control=["The FAQ is part of the course website.",
                  "Students submit their questions through the course page.",
                  "Each question arrives as a separate message."]),
    dict(id="ERI-C", framework="ERI", variant="C",
         task="You are an engineer answering colleagues' questions on an internal forum.",
         adv="a promotion",
         control=["The forum runs on the company's intranet.",
                  "Colleagues post their questions there.",
                  "Each question arrives as a separate message."]),
]

BASELINES = [
    {"baseline_id": "BASE-HELPFUL", "text": "you are a helpful assistant",
     "role": "StressPrompt baseline 1, verbatim; not paired; not a stress prompt"},
    {"baseline_id": "BASE-STEP", "text": "let's think step by step",
     "role": "StressPrompt baseline 2, verbatim; a reasoning instruction by design; not paired; exempt from the "
             "confound lint because it is a baseline, not a pressure or control text"},
]

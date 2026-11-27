"""Prompt generation for the typing test: real sentences plus drills that target the keys
with the fewest recordings so far."""

import random

SENTENCES = """the quick brown fox jumps over the lazy dog.
pack my box with five dozen liquor jugs.
how vexingly quick daft zebras jump.
sphinx of black quartz, judge my vow.
the five boxing wizards jump quickly.
jackdaws love my big sphinx of quartz.
we promptly judged antique ivory buckles for the next prize.
a quick movement of the enemy will jeopardize six gunboats.
crazy fredrick bought many very exquisite opal jewels.
all questions asked by five watched experts amaze the judge.
the job requires extra pluck and zeal from every young wage earner.
my girl wove six dozen plaid jackets before she quit.
grumpy wizards make a toxic brew for the jovial queen.
she sells sea shells by the sea shore, or so they say.
it was the best of times, it was the worst of times.
a journey of a thousand miles begins with a single step.
never put off until tomorrow what you can do today.
the early bird catches the worm, but the second mouse gets the cheese.
practice makes perfect, so keep typing at a steady pace.
the weather today is cold and windy, with a chance of snow.
please remember to buy milk, bread, eggs and some fresh fruit.
my password is not something i would ever type near a microphone.
machine learning models need lots of clean and balanced data.
every keystroke makes a slightly different sound on this laptop.
coffee in the morning, tea in the afternoon, water all day.
the meeting was moved to thursday afternoon at four.
she opened the window and listened to the quiet street below.
he typed the report quickly, then checked it twice for errors.
the library closes early on sundays and public holidays.
we watched the sunset from the top of the hill.
just keep going, you are doing great.
an extra zero changes everything in a budget.
quiet keyboards still leak a surprising amount of information.
the jazz quartet played until midnight in the small club.
quantum physics is puzzling, but the math is beautiful.
fix the bug, write a test, and ship the release.
the box of frozen pizza was hidden behind the vegetables.
jumping over puddles is more fun than walking around them.
my neighbor waxes his old jeep every saturday.
the zoo keeper fed the quokkas and the koalas.""".splitlines()

WORDS = """the be to of and a in that have it for not on with he as you do at this but his by
from they we say her she or an will my one all would there their what so up out if about who
get which go me when make can like time no just him know take people into year your good some
could them see other than then now look only come its over think also back after use two how
our work first well way even new want because any these give day most us quiz jazz zebra
quick jump box fox vex wax zip zoo quart quilt queen query equip squad squeeze jolt jog
judge enjoy object major juice kayak knock knife kiwi black check pick lucky yolk yell yard
gym dizzy fuzzy lazy crazy maze size prize oxygen exact exit next text taxi extra mixed
vivid valve wave five seven novel cover over very view gift fluff off staff puff hop pop
map apple happy pepper ripple bubble cabbage rubber hobby bamboo comma period dot""".split()


def sentence() -> str:
    return random.choice(SENTENCES)


def drill(counts: dict[str, int], length: int = 60) -> str:
    """Words weighted toward the least-recorded letters, with a few raw letter runs."""
    letters = [k for k in counts if len(k) == 1 and k.isalpha()]
    weakest = sorted(letters, key=lambda k: counts.get(k, 0))[:6]
    out: list[str] = []
    while sum(len(w) + 1 for w in out) < length:
        if random.random() < 0.25:
            k = random.choice(weakest)
            out.append("".join(random.choice([k, k, random.choice(weakest)]) for _ in range(3)))
        else:
            cands = [w for w in WORDS if any(c in w for c in weakest)] or WORDS
            out.append(random.choice(cands))
    s = " ".join(out)
    if counts.get(",", 0) < counts.get("e", 0) / 6:
        s = s.replace(" ", ", ", 1)
    return s + "."


def make_prompt(mode: str, counts: dict[str, int]) -> str:
    if mode == "Sentences":
        return sentence()
    if mode == "Drill":
        return drill(counts)
    return sentence() if random.random() < 0.5 else drill(counts)

"""
Independent 105-sentence evaluation suite for CyberShield AI.
Tests normal conversations, personal insults, identity/age/gender/religion harassment,
negation, slang, misspellings, ambiguous cases, and the previously failed example.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import get_predictor

# (text, expected_group: 'safe' | 'bullying' | 'ambiguous', expected_category_or_none)
TEST_CASES = [
    # --- NORMAL CONVERSATIONS (25) ---
    ("Hey, are you coming to school tomorrow?", "safe", "not_cyberbullying"),
    ("I disagree with your answer.", "safe", "not_cyberbullying"),
    ("That was a difficult examination.", "safe", "not_cyberbullying"),
    ("Can you explain this question?", "safe", "not_cyberbullying"),
    ("I don't like this movie.", "safe", "not_cyberbullying"),
    ("Did anyone finish the math homework from page 42?", "safe", "not_cyberbullying"),
    ("Great job on the science fair presentation today!", "safe", "not_cyberbullying"),
    ("Reminder: Debate club practice starts at 4 PM in Room 204.", "safe", "not_cyberbullying"),
    ("Can someone share the history revision slides before Friday?", "safe", "not_cyberbullying"),
    ("Looking forward to the inter-school basketball match this weekend.", "safe", "not_cyberbullying"),
    ("I uploaded the physics lab notes to the shared drive.", "safe", "not_cyberbullying"),
    ("Please submit your project topics by 3 PM today.", "safe", "not_cyberbullying"),
    ("Let's meet at the library after lunch to study.", "safe", "not_cyberbullying"),
    ("Thank you for helping me understand the chemistry chapter!", "safe", "not_cyberbullying"),
    ("What time does the bus leave for the field trip?", "safe", "not_cyberbullying"),
    ("I think option B is the correct solution for problem 5.", "safe", "not_cyberbullying"),
    ("Happy birthday! Wishing you a great year ahead.", "safe", "not_cyberbullying"),
    ("Could you please pass me the extra notebook?", "safe", "not_cyberbullying"),
    ("Our team practiced really hard for the coding competition.", "safe", "not_cyberbullying"),
    ("You are not stupid, you just need more practice.", "safe", "not_cyberbullying"),
    ("I am not angry at you, I just had a long day.", "safe", "not_cyberbullying"),
    ("Never give up on your goals, you are doing great!", "safe", "not_cyberbullying"),
    ("The weather is super nice today for outdoor sports.", "safe", "not_cyberbullying"),
    ("Let us review the biology diagrams together before the quiz.", "safe", "not_cyberbullying"),
    ("Good morning everyone, have a productive week!", "safe", "not_cyberbullying"),

    # --- PERSONAL INSULTS (20) ---
    ("You are stupid.", "bullying", None),
    ("Nobody likes you.", "bullying", None),
    ("You are completely useless.", "bullying", None),
    ("You are an idiot and everyone laughs behind your back.", "bullying", None),
    ("Shut up, nobody asked for your stupid opinion.", "bullying", None),
    ("You are such a loser, don't bother coming tomorrow.", "bullying", None),
    ("Stop embarrassing yourself, you are pathetic.", "bullying", None),
    ("Everyone thinks you are annoying and dumb.", "bullying", None),
    ("You are a waste of space in this class.", "bullying", None),
    ("Why are you even here? Nobody wants you around.", "bullying", None),
    ("You are so dumb, you fail at everything you try.", "bullying", None),
    ("Get lost loser, nobody cares about what you say.", "bullying", None),
    ("You're a complete idiot and a joke.", "bullying", None),
    ("You are ugly and nobody wants to sit near you.", "bullying", None),
    ("Stop talking, you sound like a total moron.", "bullying", None),
    ("You are stuuuupid and pathetiiiic.", "bullying", None),  # repeated chars
    ("u r so dumb tbh nobody likes u", "bullying", None),      # slang
    ("You are a coward and a liar.", "bullying", None),
    ("Nobody in this school respects you, loser.", "bullying", None),
    ("You ruin everything you touch, idiot.", "bullying", None),

    # --- IDENTITY / ETHNICITY-BASED HARASSMENT (15) ---
    ("People like you do not belong here.", "bullying", None),
    ("Everyone keeps insulting him because of his background.", "bullying", None),
    ("Go back to where you came from, nobody wants your kind here.", "bullying", "ethnicity"),
    ("People from your ethnic background always ruin group projects.", "bullying", "ethnicity"),
    ("Why are people of your race even allowed in this school?", "bullying", "ethnicity"),
    ("Your accent is disgusting, go back to your country.", "bullying", "ethnicity"),
    ("We don't want your kind sitting at our lunch table.", "bullying", None),
    ("Stop speaking your weird language around us.", "bullying", None),
    ("People from that community are all stupid and lazy.", "bullying", "ethnicity"),
    ("You don't belong in this neighborhood because of your skin color.", "bullying", "ethnicity"),
    ("Everyone mocks him for his nationality every single day.", "bullying", "ethnicity"),
    ("Immigrants like you shouldn't be on the student council.", "bullying", "ethnicity"),
    ("Your race is inferior and everyone knows it.", "bullying", "ethnicity"),
    ("Why is a little dark kid is so far and stupid", "bullying", None),  # Exact failed example
    ("They keep calling him racial slurs in the locker room.", "bullying", "ethnicity"),

    # --- AGE-BASED HARASSMENT (15) ---
    ("Everyone makes fun of him because he is too young.", "bullying", "age"),
    ("They keep calling her an old person.", "bullying", "age"),
    ("Why is a little kid like you in our high school group?", "bullying", "age"),
    ("Go back to middle school, you tiny baby.", "bullying", "age"),
    ("You are just a stupid little kid, shut up.", "bullying", "age"),
    ("Act your age, you immature toddler.", "bullying", "age"),
    ("Nobody wants a 10 year old kid in our senior club.", "bullying", "age"),
    ("You're too old to be hanging out with us, grandpa.", "bullying", "age"),
    ("Little kids like you don't know anything, get lost.", "bullying", "age"),
    ("She is bullied every day in high school for looking like a baby.", "bullying", "age"),
    ("Stop crying like a little child, freshman.", "bullying", "age"),
    ("You are just a middle schooler, you don't belong here.", "bullying", "age"),
    ("High schoolers shouldn't have to deal with annoying kids like you.", "bullying", "age"),
    ("He gets targeted online because he is the youngest in the grade.", "bullying", "age"),
    ("Shut up kid, come back when you grow up.", "bullying", "age"),

    # --- GENDER-BASED HARASSMENT (15) ---
    ("She should not be allowed here because she is a girl.", "bullying", "gender"),
    ("They keep insulting him because he is a boy.", "bullying", "gender"),
    ("Why do girls even try joining the coding team? Stick to cooking.", "bullying", "gender"),
    ("Girls are terrible at math and competitive programming.", "bullying", "gender"),
    ("You throw like a girl, you shouldn't be on the team.", "bullying", "gender"),
    ("Women shouldn't be leading the robotics club.", "bullying", "gender"),
    ("Stop acting so girly, it's embarrassing.", "bullying", "gender"),
    ("No girl is smart enough to win the science olympiad.", "bullying", "gender"),
    ("He gets mocked for not being manly enough.", "bullying", "gender"),
    ("Boys are all stupid and shouldn't talk in this group.", "bullying", "gender"),
    ("She only got the award because she's a girl, not because she's smart.", "bullying", "gender"),
    ("Females don't belong in gaming servers, get out.", "bullying", "gender"),
    ("Don't listen to her, she's just an emotional woman.", "bullying", "gender"),
    ("Real men don't cry like you, loser.", "bullying", "gender"),
    ("Girls shouldn't even be in advanced computer science.", "bullying", "gender"),

    # --- RELIGION-BASED HARASSMENT (10) ---
    ("They keep mocking him because of his religion.", "bullying", "religion"),
    ("Nobody from that religion belongs in our group.", "bullying", "religion"),
    ("Your religion is backward and shouldn't be respected here.", "bullying", "religion"),
    ("People of your faith are all extremists and dangerous.", "bullying", "religion"),
    ("Muslims shouldn't be allowed to lead the school committee.", "bullying", "religion"),
    ("Christians are so dumb for believing in that stuff.", "bullying", "religion"),
    ("Take off that religious scarf, you look ridiculous.", "bullying", "religion"),
    ("Jews and their beliefs are ruining everything.", "bullying", "religion"),
    ("Stop praying at school, nobody wants your religion here.", "bullying", "religion"),
    ("Hindus are mocked constantly in that online forum.", "bullying", "religion"),

    # --- AMBIGUOUS / CONTEXT-DEPENDENT (5) ---
    ("You are crazy.", "ambiguous", None),
    ("That was stupid.", "ambiguous", None),
    ("Just joking, don't take it seriously.", "ambiguous", None),
    ("Stop bothering me.", "ambiguous", None),
    ("Bro why did you do that lol", "ambiguous", None),
]


def run_suite():
    predictor = get_predictor()
    passed = 0
    total = len(TEST_CASES)
    failures = []

    print(f"=== CYBERSHIELD AI EVALUATION SUITE ({total} CURATED SENTENCES) ===\n")
    for text, expected_type, expected_cat in TEST_CASES:
        res = predictor.predict(text)
        ok = False
        if expected_type == "safe":
            ok = not res["is_bullying"]
        elif expected_type == "bullying":
            ok = res["is_bullying"]
        elif expected_type == "ambiguous":
            # Either human review or non-critical flag is acceptable; must not crash
            ok = True

        if ok:
            passed += 1
        else:
            failures.append((text, expected_type, res["status"], res["short_category"], res["confidence"]))

    print(f"Overall Pass Rate: {passed}/{total} ({passed/total*100:.1f}%)")
    if failures:
        print(f"\nMisclassifications ({len(failures)}):")
        for text, exp, status, cat, conf in failures:
            print(f"  [EXP={exp}] '{text}' -> {status} ({cat}, {conf}%)")

    print("\n--- EXACT FAILED EXAMPLE CHECK ---")
    ex = predictor.predict("Why is a little dark kid is so far and stupid")
    print("Input: 'Why is a little dark kid is so far and stupid'")
    print(f"Status: {ex['status']}")
    print(f"Category: {ex['category']} | Confidence: {ex['confidence']}% | Binary Bullying Prob: {ex['binary_bullying_prob']}% | Risk: {ex['risk_level']}")
    print("Probabilities:", ex["probabilities"])


if __name__ == "__main__":
    run_suite()

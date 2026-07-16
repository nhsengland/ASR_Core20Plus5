# Transcript Visualisation

**Legend**
- `**word**` = medical concept
- `~~word~~` = low confidence (`conf < 0.5`)
- `**~~word~~**` = high confidence + wrong (`conf > 0.9`, `sub`)
- `[word]` = annotator-uncertain (`UNSURE` inner text, inclusive only)

## SECTION 1 — GROUND TRUTH

### GROUND TRUTH (strict — UNIN/UNSURE removed)

Hello there. Uh, good afternoon. This is Jack. I do. Yes, uh, my name is Jack Armani. And my date of birth is twelve August nineteen fifty eight. Yes, I am. I am. So, I woke up, um, this morning, and, um. Hello? Uh so I'm a bit worried 'cause I woke up this morning, about an hour ago, and I couldn't move my left arm any more. Um. Well like, I feel no pain but just, uh, can't move it. Yes. No. No, uh, it's really the first time. Uh no, uhf, everything as usual. Um, no. Mmm, no, really the, mmm, the arm feels fine, apart from me not being able to move it. No, but um, I feel a bit of tingling on the left side of my face. Uh, since I woke up. Um, since I started to feel the , since, since the the arm really it stopped moving, so an hour ago. Um. Mmm, no, not really, it's just. Uh, having like a bit of issues like, uh, I was trying to drink earlier and a bit and and the tingling on, on the left side. Um, yeah. Um, yeah it feels a, a bit harder . It's more complicated maybr, maybe um, be more slow. I need to think more about it. Uh, no. Is this something I should be worried about? Hmm, wow. Would, should I call , would you be able to call the ambulance for me? OK. OK. OK. Thank you. . Um. I have, uh, type two **diabetes** and, uh, high **blood** **pressure.** Um, I'm taking **Metformin** **losartan** and **Amlodipine.** Um, only penicillin, I believe. Uh, my dad has got, um, heart disease. But, uh, but don't, I don't know more detail. Not really. Uh, yes. Uh, I used to. Uh, I will have a few drinks over the weekend. Um, maybe a, a couple more during the week. Uh, uh, beers, uh, like pints. Yes, yes. The the arm still can't move and I think the speech is getting a bit harder. OK. OK. Is there anything I should be doing now? OK. OK, I'm gonna go to the door. Thank you.

### GROUND TRUTH (inclusive — UNSURE inner text kept)

Hello there. Uh, good afternoon. This is Jack. I do. Yes, uh, my name is Jack Armani. And my date of birth is twelve August nineteen fifty eight. Yes, I am. I am. So, I woke up, um, this morning, and, um. Hello? Uh so I'm a bit worried 'cause I woke up this morning, about an hour ago, and I couldn't move my left arm any more. Um. Well like, I feel no pain but just, uh, can't move it. Yes. No. No, uh, it's really the first time. Uh no, uhf, everything as usual. Um, no. Mmm, no, really the, mmm, the arm feels fine, apart from me not being able to move it. No, but um, I feel a bit of tingling on the left side of my face. Uh, since I woke up. Um, since I started to feel the , since, since the the arm really it stopped moving, so an hour ago. Um. Mmm, no, not really, it's just. Uh, having like a bit of issues like, uh, I was trying to drink earlier and [I'd be bold] a bit and and the tingling on, on the left side. Um, yeah. Um, yeah it feels a, a bit harder . It's more complicated maybr, maybe um, be more slow. I need to think more about it. Uh, no. Is this something I should be worried about? Hmm, wow. Would, should I call , would you be able to call the ambulance for me? OK. OK. OK. Thank you. [Sure] . Um. I have, uh, type two **diabetes** and, uh, high **blood** **pressure.** Um, I'm taking **Metformin** **losartan** and **Amlodipine.** Um, only penicillin, I believe. Uh, my dad has got, um, heart disease. But, uh, but don't, I don't know more detail. Not really. Uh, yes. Uh, I used to. Uh, I will have a few drinks over the weekend. Um, maybe a, a couple more during the week. Uh, uh, beers, uh, like pints. Yes, yes. The the arm still can't move and I think the speech is getting a bit harder. OK. OK. Is there anything I should be doing now? OK. OK, I'm gonna go to the door. Thank you.

## SECTION 2 — PRE-VAD HYPOTHESIS

PRE-VAD HYPOTHESIS (Whisper large-v3, no VAD, no anti-hallucination settings)

~~Hello~~ there, good afternoon, this is Jack. Hi there. **~~Yes,~~** my name is Jack Armani, and my date of birth is 12 August 1958. **~~Yes,~~** I am. Hi, so I woke up this morning ~~and...~~ Hello? **~~Yes.~~** So I'm a bit worried because I woke up this morning about an hour ago. **~~Yes.~~** **~~Yes.~~** And I couldn't move my left arm anymore. Well, like, I feel no pain, but just can't move it. **~~Yes.~~** No. No, it's really the first time. No, everything as usual. No. No. No, really. The arm feels fine, apart from me not being able to move it. ~~No.~~ ~~No,~~ but I feel a bit of tingling on the left side of my face. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes. Yes.

Repeat block: 'yes yes yes' ×93 starting at hyp_idx 118

## SECTION 3 — POST-VAD HYPOTHESIS

POST-VAD HYPOTHESIS (Silero VAD + anti-hallucination settings: condition_on_previous_text=False, no_speech_threshold=0.6, compression_ratio_threshold=2.4, logprob_threshold=-1.0, temperature=0)

Hello there, good afternoon, this is Jack. Hi there. Yes, my name is Jack Armani and my date of birth is 12 August 1958. Yes, I am. Hi, so I woke up this morning and... Hello. Hi, ~~yes.~~ So I'm a bit worried because I woke up this morning about an hour ago and I couldn't move my left arm anymore. ~~Well,~~ like, I feel no pain ~~but~~ just can't move it. Yes. No. No. It's really the first time. No. Everything as usual. No. No, really. The arm feels fine apart from me not being able to move it. No. But I feel a bit of tingling on the left side of my face since I woke up, since I started feel the thing ~~that~~ since the ~~the~~ arm really stopped moving so an hour ago um not not really just having like a bit of issues like i was trying to drink earlier and i dribbled a bit and and the tingling on on the left side um yeah um yeah it feels a bit harder it's more complicated maybe and be more slow ~~i~~ need to think more about it ~~i~~ know this is something i should be worried about wow should i call would you be able to call the ambulance for me okay okay thank you sure um i have ~~uh~~ type 2 **diabetes** and high **blood** **pressure** um i'm taking **melformin** **losartan** and **amlodipine** ~~um~~ only penicillin i believe my dad has got um heart disease but um ~~i~~ don't know more detail not really uh yes i used to uh i will have a few drinks over the weekend um maybe a couple more during the week uh beers uh like pints yes yes the the arm still can't move and i think this ~~beach~~ is ~~is~~ getting a bit harder. Okay, okay, is there anything I should be doing now? Okay, okay, I'm gonna go to the door, thank you.

No trail detected

Note: word timestamps are relative to the VAD-filtered audio, not original wall-clock time.

## SECTION 4 — MEDICAL CONCEPT SUMMARY TABLE

| Concept (ref) | Pre-VAD hyp word | Pre-VAD conf | Pre-VAD align | Post-VAD hyp word | Post-VAD conf | Post-VAD align |
|---------------|------------------|--------------|---------------|-------------------|---------------|----------------|
| diabetes | Yes. | 0.955682 | sub | diabetes | 0.999843 | match |
| blood | Yes. | 0.965955 | sub | blood | 0.99994 | match |
| pressure. | Yes. | 0.9611 | sub | pressure | 0.999891 | match |
| Metformin | Yes. | 0.977871 | sub | melformin | 0.635567 | sub |
| losartan | Yes. | 0.973315 | sub | losartan | 0.55934 | match |
| Amlodipine. | Yes. | 0.977649 | sub | amlodipine | 0.853381 | match |

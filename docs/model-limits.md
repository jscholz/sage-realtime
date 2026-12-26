# Known limits of the speech stream

This page records weaknesses of the model's spoken output that were measured on
a running server, what causes them as far as we know, and which rules in the
code exist because of them. It is a record of evidence, not a design document.
Numbers come from `bench/speech_fidelity.py` (see `sage_bench/README.md`).

## How speech is produced

The model works in one-second units. In each unit that it speaks, the language
model writes a piece of text of its own choosing, and the speech-token model
then produces a fixed amount of speech for that unit: about 25 speech tokens,
one second of audio. The amount of speech does not depend on how much text was
written in the unit.

## Finding 1: errors follow the pace of the text

The language model's pace varies. Fluent prose comes out at about 13 to 15
characters of text per second, which is also what one second of speech can
voice. Lists, numbers, names and technical terms come out more slowly, often 6
to 10 characters per second, and some units carry no text at all while still
producing a second of audio. When the text is slow, one or two words are
stretched over a full second. When it is fast (16 characters per second and
more), the speech falls behind the text it is being given.

Measured word error rate of the spoken audio against the server's own reply
text, by the pace of the text in each 15-second window (three repeats per case;
the transcriber's own error on clean speech has not been subtracted, so the
absolute figures are upper bounds):

| Text pace (characters per second) | Plain result texts | Technical result texts |
|---|---|---|
| 12 to 16.5 | 2 to 3.5% | 6 to 13% |
| 9 to 12 | 5 to 8% | 12 to 25% |
| under 9 | 8 to 14% | 22 to 50% |

The same ordering appears in every configuration measured. Technical content is
about 2.5 times as error-prone as plain prose at the same pace, in every
ten-second stretch of a reply and not only late in it. Listeners describe the
slow case as speech that is slow, drawn out or clipped, and the errors as a few
wrong words or one garbled sentence.

What did not change the error rate when switched: a sliding window on the
speech-token model's context, a full-precision cache for the token-to-waveform
stage, greedy instead of sampled action decisions, and a degraded microphone
uplink during the reply (10% of 40 ms blocks concealed, with room noise).
Overall word error rate was 5.4 to 5.5% in all of these against 5.4% for the
default on plain texts, and 11 to 15% against 13.7% on technical texts.

A speech budget that follows the amount of text was tried and rejected. On
the branch `speech-pace` (not merged), each spoken unit got as many speech
tokens as the reply's text so far was owed and had not yet had, at 1.5, 1.8
and 2.1 tokens per character, between 8 and 34 per unit, in place of the fixed
second. Word error rate by text pace, three repeats per case:

| Text pace (characters per second) | Fixed second | 1.8 per character | 1.5 | 2.1 |
|---|---|---|---|---|
| Plain texts, 12 to 16.5 | 3.8% | 11.0% | 18.0% | 13.7% |
| Plain texts, 9 to 12 | 3.7% | 18.0% | 30.6% | 18.4% |
| Plain texts, under 9 | 14.1% | 19.7% | 81.0% | 23.2% |
| Technical texts, 12 to 16.5 | 18.5% | 23.5% | n/a | 14.5% |
| Technical texts, 9 to 12 | 11.5% | 22.8% | n/a | 25.7% |

The speech-token model evidently depends on the one-second chunk it was
trained with: cut to the length of the text, its speech gets worse, not
better. In 434 recorded reply openings, where the model was free to end the
first chunk early, it did so in 39% of them, often after a handful of tokens
for ten or more characters, so its own "end" is no measure of the words
either. No setting controls the pace today. What sets it is how much text
the language model writes per second, which is where further work would
have to look.

## Finding 2: very long unbroken speech turns into non-words

The speech-token model keeps one running context per reply, about 29 positions
per spoken second. In traced runs, replies that stayed under about 1,100 to
1,600 positions were spoken correctly to the last word. Once the running
context passed about 1,600 to 1,800 positions without being cleared, the audio
turned into non-words while the text stayed correct.

Restarting the speech context at a sentence boundary inside a reply was tried
and rejected: the first words after every restart were damaged ("As he drew
closer" came out as non-words). A sliding window that drops only the oldest
part kept 75-second replies intelligible in four of four runs, with an
occasional one-word slip where the window trims. That work is on a branch and
is not merged, because the benchmark's long-reply cases produced replies too
short to measure it. It may also turn out that this threshold is accumulated
lag from Finding 1 and not a context size as such.

## Finding 3: the model can start a reply into silence

With free speech and sampled decisions, the model chooses each second whether
to listen or speak. Over minutes without user speech a sampled "speak"
eventually fires and the model invents a reply to nothing. Rule in the code: at
a turn boundary a new reply or delegation may start only if something is owed
(the user spoke since the last reply, a result or live text arrived, a grant,
or a supervisor request). `unprompted_replies: true` restores the old
behaviour. This rule is covered by tests but has not been demonstrated on a
real server: sessions of digital silence did not provoke the behaviour, which
was seen with low room noise.

## Finding 4: a device canceller leaks until it has adapted

A phone's own echo canceller needs about 2.3 to 3.3 seconds of played audio to
adapt after its audio path starts. Until then the reply returns through the
microphone at nearly full level. A server that trusts the client's
cancellation then cuts each reply on its own echo, and the canceller never gets
the continuous audio it needs. Rule in the code: for sessions that cancel their
own echo, microphone audio during reply playback is ignored until four seconds
of reply audio have been played (`echo_warmup_ms`). Three seconds was not
enough on a real server, because the server's count runs ahead of the device by
the playback delay. During the window the user cannot interrupt by voice.

## Finding 5: a result is sometimes summarised, not read

Given an agent's answer to speak, the model usually says it word for word,
but not always. In three runs of the `call_read_aloud` scenario (a 249-word
answer delivered in three parts of 106, 102 and 41 words), two runs spoke
every part word for word; in the third the model gave a 31-word summary of
the first part and dropped ten words of the second. The parts still followed
each other one to two seconds apart and the closing question was spoken.
Nothing in the code prevents this today. In the same runs the audio had
word slips in the slower stretches of a part, and once about four seconds
of non-words where one part ended and the next began (Finding 1).

## Rules that follow from call failures

These are recorded in `sage_assist/README.md` with their evidence: no
after-the-fact check or correction in calls, and a supervisor delegation that
always reaches the backend, whose answer is spoken unless the voice already
gave it.

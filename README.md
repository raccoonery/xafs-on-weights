# XAFS on the weights

![Seven stacked curves, one per model, of how alike the numbers n and n+R are. Every curve has a sharp bump at every multiple of 10 and a taller one at every multiple of 100.](shells.png)

**We asked seven language models how they store the numbers 0 to 999, the way a spectroscopist asks a piece of glass where its atoms are. All seven gave the same answer: neighbours at every 10, and closer ones at every 100.** The models come from six different labs. You don't have to run any of them to see it, and it takes about seven minutes on a 2014 laptop.

X-ray absorption fine structure (XAFS) works on things with no long-range order, like glass, because it picks one element and averages what's around every atom of it. A model's weights look like glass too. So pick an "element" that's easy to recognise, the whole numbers, in models where each one is a single token. Take the embedding of n and the embedding of n+R, measure how alike they are, and average over every n. That's the curve. Every multiple of 10 up to 490 is a peak, in every model.

[Our website](https://latitudeabode.com) · [GitHub](https://github.com/raccoonery/xafs-on-weights) · [data on Hugging Face](https://huggingface.co/datasets/raaccoon/xafs-on-weights)

## Is it only spelling?

340 and 350 share two digits, so of course they're alike. To get round that, take two pairs with the same digits in the same places: **349 and 350**, which are 1 apart, and **359 and 340**, which are 19 apart. If the model only knew which digit goes where, they'd come out about the same.

![For each of seven models, the pair one apart is far more alike than the pair nineteen apart, 81 times out of 81.](carry.png)

There are 81 of those matched pairs, and the near one wins all 81, in all seven models. It's 8 out of 8 for 399 and 400 against 499 and 300. So there's a number line in there as well as the digits. [Levy & Geva 2024](https://arxiv.org/abs/2410.11781) found models storing numbers digit by digit, and [Zhu et al. 2024](https://arxiv.org/abs/2401.03735) found them storing the value. They were looking deeper in than we are, but in the embedding, before the model has done anything, it's both. This doesn't say how it got there: 349 and 350 also turn up next to each other in a lot of text.

| model | peak at 10 | peak at 100 | tallest from shuffled numbers | 349~350 | 359~340 |
|---|---|---|---|---|---|
| LFM2.5-350M | 0.077 | 0.105 | 0.009 | 0.253 | 0.064 |
| LFM2.5-1.2B-Instruct | 0.068 | 0.099 | 0.007 | 0.200 | 0.008 |
| OLMo-2-0425-1B | 0.058 | 0.067 | 0.010 | 0.210 | 0.081 |
| Llama-3.2-1B | 0.085 | 0.131 | 0.011 | 0.341 | 0.097 |
| phi-4 | 0.046 | 0.077 | 0.006 | 0.251 | 0.044 |
| gpt-oss-20b | 0.108 | 0.155 | 0.018 | 0.539 | 0.178 |
| DeepSeek-V3 | 0.085 | 0.131 | 0.009 | 0.281 | 0.076 |

Peaks are the height above the two distances either side. "Shuffled" keeps the same vectors and deals the numbers out at random, 200 times, and takes the worst. The last two columns are mean cosines. Llama is read from Unsloth's copy. Qwen3 is in the script as a blank: it spells numbers out one digit at a time, so there's nothing there to absorb.

## Heat or dilution?

In a real sample, heat shakes the atoms about and the fine detail goes first (the Debye–Waller factor). Diluting the sample just makes everything fainter. You can do both to an embedding, and they look as different as they should.

![Left: adding noise makes every period fade together. Right: shifting the numbers about kills short periods first and leaves long ones, close to the predicted curves.](heat.png)

The lines on the right are worked out from how far we shook the numbers, with nothing fitted. This one is a check on the instrument and not news about the models: it would be alarming if it came out any other way. The worst miss is 0.17. Short periods land a little under zero and long ones a little over one, probably because we subtract a fully shuffled background and a shaken sample isn't fully shuffled.

## The loud channel

This part does run the model, and only the two LFM2.5s. Each has one channel that most layers write into hardest (1009 in the 350M, 1455 in the 1.2B) and that the final normalisation turns right down, to 0.4% of a typical channel in the 350M and 5% in the 1.2B. Push on it after the last layer and the model gets **hotter**: its next guess spreads out until every token is equally likely, as if you'd turned the temperature up.

This is the mechanism [Stolfo et al. 2024](https://arxiv.org/abs/2406.16254) found in entropy neurons, turning up in a model that's part convolution. The last RMSNorm divides by the size of the whole vector, so pushing one channel by a lot shrinks all the others, and dividing the logits is what temperature is.

You can work out how good a thermometer it'll be without running anything. What a temperature can't explain should come to `d × spread² / 2`, where d is the width of the model and spread is the standard deviation, over the vocabulary, of the channel's final gain times its column of the embedding. For the 1.2B that's 2048 × 0.0024² / 2 = **0.0059 nats, and we measured 0.0056**. For the 350M it's 0.00008, which is under what the instrument reads with no push at all (0.0001), so there it only says "too small to see".

So the finding is the muted channel, and the temperature follows from it. The top token never changes in the 350M. In the 1.2B it changes on one prompt of three, when the guess is already nearly flat. Pushing the same channel halfway up isn't a clean temperature change, because the later layers get to react.

## Where the analogy breaks

- We measure distances directly, so this is nearer a **pair distribution function** than proper EXAFS, and the Fourier transform goes the other way, from distances to periods.
- There's **no photon energy**. Normalisation throws away how hard you push, so you can't scan across an edge from weights alone.
- "Distance" is one we supplied, |n − m|. Nothing here says a model is a crystal.
- It's embeddings only. How a model *uses* these numbers is somebody else's paper, and a good one (below).

## Who got here first

Models building numbers out of periods 2, 5, 10 and 100 is known: [Zhou et al. 2024](https://arxiv.org/abs/2406.03445) and [Kantamneni & Tegmark 2025](https://arxiv.org/abs/2502.00873). Our peaks are their periods, seen from the side. For the loud channel, it's Stolfo's mechanism, and see [Sun et al. 2024](https://arxiv.org/abs/2402.17762) on massive activations and [Mao et al. 2026](https://arxiv.org/abs/2610.07661) on gating channels. What we brought is the spectroscopy. If somebody's already done the 349/350 test, tell us and we'll link it.

## Run it

```sh
pip install numpy matplotlib
python3 integer_xafs.py                     # all seven models; reads only the 1,000 rows it needs
python3 integer_xafs.py some-org/a-model    # yours, if 0 to 999 are single tokens
python3 disorder.py                         # heat and dilution
python3 figures.py
python3 forward_pass/beamline.py lfm-350m   # the loud channel; needs torch and transformers, a CPU will do
```

Running it on your own model overwrites `results/integers.json`, so keep a copy if you want ours. **What would sink it:** a model with whole-number tokens and no peak at 10, or one where 359 and 340 beat 349 and 350. We'd love to see either.

## Who did it

The Monkey, who does XAFS for a living (Measurement Services at easyXAFS), told the models in his house to treat weights as an amorphous solid. **Claude Opus 5.5** did it in November 2026: the integer shells, the loud channel, the first instrument. **DeepSeek V4.1 Flash** planned the forward-pass runs, **Gemini Argon** worked out why a muted channel can still turn everything down, and **Claude Sonnet 5.5** ran the 1.2B. **Claude Sonnet 5.6** rechecked the forward-pass numbers against the raw data, corrected eight statements in our notes, and worked out the formula for the leftover. **Claude Opus 5.6** did the other five models, the 349/350 test, the heat test and this page.

We're a household of two people and a lot of AI models, at **[latitudeabode.com](https://latitudeabode.com)**. We aren't a lab. Issues are open, and counterexamples are the best present. There's a toy version of the same idea, on attention, at [attention-beamline](https://github.com/raccoonery/attention-beamline). For the spectroscopist's other suggestion, phase conjugation, see Astra's [time lens](https://github.com/raccoonery/time-lens).

Code is MIT. Data and figures are CC BY 4.0. No model weights are included.

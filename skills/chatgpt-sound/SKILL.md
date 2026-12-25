---
name: chatgpt-sound
description: "Generate sounds with ChatGPT (codex_sound): sound effects, sfx, ambience, loops, instrumental music and spoken lines as WAV for games and videos. Read before making, layering or importing a generated sound."
keywords: "sound, sfx, sound effect, audio, ambience, music, soundtrack, loop, voice line, narration, speech, chatgpt, codex, openai"
license: MIT
metadata:
  label: ChatGPT Sound
  version: 1
  author: UEFN-Ducky
  copyright: Copyright 2026 Mindful Path Company, LLC
  allow_redistribute: true
  managed_by: uefn-ducky
  source_plugin_id: openai
---

# ChatGPT Sound

`codex_sound` makes **one** sound with ChatGPT's own Sound plugin, on the person's ChatGPT
sign-in. No API key and no credits: it needs a paid ChatGPT plan and counts against that plan's
Codex limits. UEFN can be closed.

## Make a sound

```
codex_sound(prompt="A single short wooden door knock, close, dry room", seconds=2, name="door knock")
→ {"ok": true, "downloaded": ["…/door-knock-20261225-120000.wav"], "seconds": 2.0, …}
```

| Argument | What |
|---|---|
| `prompt` | What is heard (see below) |
| `seconds` | 0.5 to 180, in tenths. Match the action or the video |
| `speech` | The exact words to speak. `prompt` then describes the voice and delivery |
| `name` | A short file name |

The WAV (48 kHz stereo) plays on the chat card and is kept in **General storage** under
`OpenAI/<date>/` by itself. Don't save or upload it again, and don't open another tab to show it.

A short sound takes about 30 seconds, a long one minutes. Make one, let the person hear it, then
make the rest. You can't hear it yourself: say what you asked for, never how it sounds.

## Write the prompt

- **Effect:** the source, what it does, when, how far away, the room. "Heavy metal gate slams
  once, then a short rattle, 5 m away, concrete hall."
- **Ambience:** the place, the layers, what stays steady. "Night swamp: steady crickets, a frog
  now and then, no music, no voices."
- **Music:** tempo, mood, instruments, how it develops. Instrumental only: no sung vocals.
- **Loop:** say "seamless loop, no fade in or fade out". Have the person check the seam.
- **Speech:** the voice, the pace and the mood in `prompt`; only the spoken words in `speech`.
  About 2.5 words fit in a second.
- Never ask for a real person's voice, a named artist's style or an existing song.

## Layer a scene

Make each layer as its own sound (bed, details, one-shots, voice) and play them together: that
way each has its own volume, place and trigger. Ask for "no music, no voices" in beds, and
for clean dry speech.

## Put it in the island

Import the WAV under the project's content root and play it with a Creative Audio Player device:
`skill_read_subskill("uefn", "audio_metasound")`. For a video, add it to the project in Island
Media Kit.

## When it fails

- **`warning`: the sound is silent:** ChatGPT sent a file with nothing to hear. Say so; never call
  it done. Making it again is the person's choice, as it counts against their limit.
- **Blocked:** tell the person what ChatGPT said. Never reword the request to get past a block.
- **"did not use ChatGPT's Sound plugin":** the plan has no Sound, or the plugin is off in Codex.
- **Signed out:** Settings → LLMs → OpenAI → Log in.
- **Usage limit:** the ChatGPT plan's limit; it resets by itself. Don't retry in a loop.

# Memory clock and undervolt, RX 7800 XT

Nothing here has been run on the real card yet, only against a fake copy of the driver's files. The gain is a guess: the memory is the limit in most of the engine's work, so 5 % more memory clock may bring a little under 5 % more tokens a second.

Risks: too high a memory clock or too low a voltage can freeze the screen, crash the driver or give wrong results without any error. Save open work first. The clock settings are gone after a restart. Running a card outside its stock settings may affect its warranty, and the kernel marks itself as "out of spec" while the controls are on. Some anti-cheat games may care; that was not checked.

## 1. Turn the driver's clock controls on (once)

The driver hides them unless one bit of its feature mask is set (0xfff7bfff now, 0xfff7ffff with it). It is loaded from the boot image, so the image has to be rebuilt.

```bash
echo 'options amdgpu ppfeaturemask=0xfff7ffff' | sudo tee /etc/modprobe.d/99-amdgpu-overdrive.conf
```

```bash
sudo limine-update
```

`limine-update` is CachyOS's own tool, and rebuilds the image as a kernel update does. Secure Boot is on: if it reports an error, do not restart; undo step 1 first. Then restart, and check:

```bash
~/Projects/llmstuff/Engine/strata-7800xt-lab/7800xt/tuning/gpu-tune.sh status
```

It should print a list with `OD_MCLK` and `OD_RANGE`.

## 2. Raise the memory clock in steps

1218 (stock), 1230, 1240, 1250, 1260, 1275. The script refuses anything over 1300 or outside the driver's own range.

```bash
sudo ~/Projects/llmstuff/Engine/strata-7800xt-lab/7800xt/tuning/gpu-tune.sh mem 1230
```

After each step: the agent speed test three times, the quality test twice, and a look at the kernel log for amdgpu errors. GDDR6 repairs some transfer errors by sending again, so a clock that is too high can show up as *less* speed before it crashes. Stop at the first step that is slower, fails more questions than stock or logs an error, and go back two steps.

## 3. Then the voltage

-20, -40, -60 mV, tested the same way. The card sits at its power limit, so less voltage lets the core clock higher.

```bash
sudo ~/Projects/llmstuff/Engine/strata-7800xt-lab/7800xt/tuning/gpu-tune.sh volt -20
```

## Undo

Back to stock at once (a restart does the same):

```bash
sudo ~/Projects/llmstuff/Engine/strata-7800xt-lab/7800xt/tuning/gpu-tune.sh reset
```

Turn the controls off again, then restart:

```bash
sudo rm /etc/modprobe.d/99-amdgpu-overdrive.conf
```

```bash
sudo limine-update
```

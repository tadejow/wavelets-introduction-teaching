# Lab scenarios

Instructor's scenarios for the 15 labs, one per week, written in Polish.
Each scenario follows the demo notebook of the same number in
[`notebooks/`](../../notebooks) and contains:

- learning goals and a 90-minute time plan;
- the elementary theory behind the topic, with real-life examples that
  illustrate exactly what the notebook shows;
- a step-by-step walkthrough: the `wavelets_lab` functions students write
  (live coding), the notebook cells that call them, what the output should
  look like, and questions for the group;
- a dictionary of every package, function, class and object used;
- typical student mistakes and review questions with answers.

## Files

| Scenario (source / PDF)                          | Week | Topic                                         |
|--------------------------------------------------|------|-----------------------------------------------|
| `01_images.tex` / `.pdf`                         | 1    | Images as arrays, RGB↔YCbCr, display          |
| `02_image_operations.tex` / `.pdf`               | 2    | Brightness, contrast, gamma, binarization, masks |
| `03_noise_filters_edges.tex` / `.pdf`            | 3    | Gaussian noise, Gaussian/median filters, Canny |
| `04_hilbert_space.tex` / `.pdf`                  | 4    | Hilbert space numerically                     |
| `05_fourier_series_fft.tex` / `.pdf`             | 5    | Fourier series, Gibbs, DFT/FFT, DCT           |
| `06_fourier_images.tex` / `.pdf`                 | 6    | 2D FFT of images                              |
| `07_sampling.tex` / `.pdf`                       | 7    | Convolution, sampling, aliasing, quantization |
| `08_time_frequency.tex` / `.pdf`                 | 8    | STFT and CWT scalogram                        |
| `09_multiresolution.tex` / `.pdf`                | 9    | Haar MRA, QMF filters                         |
| `10_mallat_1d.tex` / `.pdf`                      | 10   | Mallat algorithm in 1D                        |
| `11_daubechies_cascade.tex` / `.pdf`             | 11   | Daubechies, cascade algorithm, packets        |
| `12_dwt_images.tex` / `.pdf`                     | 12   | 2D DWT of images                              |
| `13_compression.tex` / `.pdf`                    | 13   | Wavelet compression                           |
| `14_denoising.tex` / `.pdf`                      | 14   | Wavelet denoising                             |
| `15_other_transforms_timeseries.tex` / `.pdf`    | 15   | Radon, Hough, Zak; time series                |
| `scenariusz.sty`                                 | –    | Common LaTeX style (layout, code listings, boxes) |

## Building

The PDFs are committed, so no LaTeX installation is needed to read them.
To rebuild after editing a source (TeX Live with `babel-polish`,
`tcolorbox`, `listings`, `titlesec`, `enumitem`, `lmodern`):

```bash
cd docs/lab-scenarios
latexmk -pdf 01_images.tex   # one scenario
latexmk -pdf *.tex           # all of them
latexmk -c                   # remove auxiliary files
```

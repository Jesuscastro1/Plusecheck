# Architecture and boundaries

V4.3 stores versioned personal references and analyzes mono 16 kHz audio with signed spectral differences. The application returns time-frequency maps, listening regions, condition warnings and scan history. The browser now plots the stored reference on its own timeline. The repeated median on the map is a statistical reference and need not resemble any one clip.

    Client WAV -> channel choice -> resample -> personal comparison -> report + listening
    Verified development audio -> log spectra -> bags -> outer-fold model -> offline metrics
    Synthetic injection -> signed components and bursts -> one-to-one matching -> audit

The three paths stay separate. The app does not import training code or emit a fault probability. Its original, enhanced, isolated and reference endpoints are unchanged. Zoom scales the scrollable charts without inventing extra spectral samples. Context playback requests the original and pauses near the end of the region plus one second. Browser timeupdate is approximate. No new recording storage, external upload, database migration or adaptive baseline was introduced.

Research modules live under experiments/v44. Feature extraction reuses the DSP Mel bank and the verified V4.1 development loader. No model is required for the browser. See [validation](validation.md) for evidence boundaries.

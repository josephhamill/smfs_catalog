# The test suite

Each test runs a piece of the app on data whose right answer is known and
fails when the app's answer differs. This page is the map: one line per file,
saying what would go wrong for you if that file failed. Each file's header
says in more detail what it checks.

## Running it

From the repository root, in the development environment:

```bash
conda activate smfs-catalog-dev
python -m pytest -q                                   # the whole suite
python -m pytest -q tests/test_scope.py               # one file
python -m pytest -q tests/test_scope.py::test_name    # one test
```

A passing run ends with a line counting the tests passed and skipped; a
failing one names each failed test and shows the values that differed.

An ordinary run leaves out the four real builds of `test_build_catalog.py`
(H4), counted as "deselected": they read your catalog, read-only, and the
curves under `/afm_data`, so their answer depends on your data as well as the
code. Run them when the build script or the catalog's layout changes:

```bash
python -m pytest -q -m real_data
```

Some files are written as a story: a run of `check("what must hold", ...)`
lines that execute when pytest loads the file. Each check is still reported as
its own test, named by its sentence (see `checkstyle.py`).

Some tests are skipped, on purpose, when what they need is absent:

- the release check of `test_version_is_current.py`, on any commit that is
  not a tagged release;
- the four real builds of `test_build_catalog.py`, when asked for, without
  your catalog and `/afm_data`;
- the v1.3.0 upgrade test of `test_catalog_version.py`, without
  `~/.local/share/smfs_catalog/test_v1.3.0.db`, the test catalog built with
  v1.3.0's code by `scripts/build_catalog.py`. The test works on a copy.

## Words used here

- **catalog**: the database the app keeps of your curve files, their sample
  details and every analysis result. Yours is
  `~/.local/share/smfs_catalog/smfs_catalog.db`; tests make their own in a
  temporary folder.
- **queue**: the list of files waiting for or under analysis on the dashboard.
- **synthetic curve**: a force curve made by `curve_factory.py` from a known
  recipe (chains of given length that let go at a given force), so the right
  answer is known.
- **event** / **non-event**: a curve with or without a rupture the detector
  accepts.
- **ROI**, **segment**, **rupture**: the stretch of the retract curve where
  something happens, each stretch of chain pulled between two ruptures, and
  the point where a chain lets go.
- **rupture algorithm**: how the rupture point is placed: the low-pass
  maximum, the drawdown walk-back, or Muggeo's segmented regression.
- **WLC**, **FJC**: the worm-like and freely-jointed chain models fitted to a
  segment; **l_p** is the persistence length, **l_c** the contour length.
- **2DH**: the two-dimensional histogram of force against extension over many
  curves.
- **hit criteria**: the bounds you set on curve values; a curve inside all of
  them is a hit.
- **parameter set**: one person's analysis settings; the set in force is the
  one of the person whose file is first in the queue.
- **manifest**: the file written beside every export that records which
  curves, which settings and which app version made it.
- **cache**: results stored in the catalog and reused while the parameters
  and the code are unchanged.
- **reads the source**: a test that reads the app's code as text instead of
  running it, used where running it would need a screen, a catalog and real
  curve files. Those tests are listed under R below.

## What each file protects

**A. Analysis of one curve: from the raw deflection to events, segments,
ruptures and fits.**

- **A1** `test_signal_processing.py`: filtering, baseline, invOLS or contact
  detection could give wrong values, or none, on short or malformed curves.
- **A2** `test_roi_detection_boundaries.py`: very short or mismatched curves
  could crash detection, or give a derivative from misaligned signals.
- **A3** `test_event_detector.py`: events and ruptures could be detected with
  settings other than those chosen, or the detector's defaults could change.
- **A4** `test_outer_event_segmentation.py`: the wrong segment could be
  reported, or a manual segment pick could survive a changed event.
- **A5** `test_rupture_peak.py`: a weak rupture after a strong one could be
  given the strong one's force, or a cut-off peak could go unflagged.
- **A6** `test_drawdown_walk_back.py`: the walk-back rupture point and force
  could be wrong, or its status could hide what the answer rests on.
- **A7** `test_muggeo_segmented.py`: the Muggeo rupture point could differ
  from the published R package, or a failed fit could still report a force.
- **A8** `test_segment_fit_settings.py`: segment fits could run with settings
  other than those chosen, or reuse stored events after a setting changed.
- **A9** `test_chain_models.py`: fits with the other chain models (Bouchiat
  WLC, extensible WLC, FJC, extensible FJC) could give wrong parameters.
- **A10** `test_force_sign.py`: a sign flip in the force would make every
  peak search pick the wrong extreme.
- **A11** `test_fit_uncertainty.py`: WLC error bars could be several times too
  small, or old stored fits could mix with new ones.
- **A12** `test_landmarks_are_referenced.py`: contact, onset and rupture
  positions could carry the stage's drift between curves, hiding or faking
  trends.
- **A13** `test_loading_rate.py`: loading rates could disagree with the
  loading stiffness, be biased low, or be guessed when the sample rate is
  missing.
- **A14** `test_saved_curve_analysis.py`: a curve could be saved with
  results from two parameter sets, or a failed calculation recorded as a
  non-event.
- **A15** `test_analysis_worker.py`: a file could be classified when its data
  was unreachable, reported done after a failure, or skipped while stepping.
- **A16** `test_analysis_worker_settle.py`: a file could be reported done
  twice, or done although its status was never saved.
- **A17** `test_roi_pipeline_cache_policy.py`: a forced recompute could reuse
  stored events, or a failed invOLS fit could be replaced by another value.
- **A18** `test_segment_override.py`: your hand-picked segments could be
  ignored, applied to other curves, or kept after the curve was re-segmented.
- **A19** `test_segment_summary_bulk.py`: per-curve forces, fits, dF or dX
  could be wrong or missing in every table, plot and criterion built on them.
- **A20** `test_values_keep_every_digit.py`: two settings differing in the
  eighth digit could share cached results, or stored values could be rounded.
- **A21** `test_recorded_curve_results.py`: any change to what the analysis
  computes on the synthetic curves (events, segments, fits, summaries) fails
  here.
- **A22** `test_landmark_not_found.py`: a contact or snap-off that was not
  found could be stored as the trace end, faking Contact→snap-off and every
  landmark measured from it; a curve with one landmark missing could make the
  ROI, WLC and isoforce windows fail, or lose the marker of the landmark that
  was found, a partly stored result could turn an event into a non-event, and
  the 2D histograms could fail on a stored missing value.
- **A23** `test_onset_hysteresis.py`: noise that crosses the onset threshold
  inside a dip could end the onset search too early, or a hysteresis of 0
  could move an onset from where it was.
- **A24** `test_invols_transform_path.py`: forces and extensions could be
  converted with another invOLS than the one in force for the trace (its own
  fit or an applied ensemble mean), a failed own fit could stop a trace that
  has an ensemble value, or the own fit could overwrite an applied value.
- **A25** `test_invols_cache_identity.py`: results computed under one invOLS
  could be reused after another was applied, or a file recomputed although
  nothing it depends on changed.

**B. Results over many curves: histograms, 2DH, distribution and mixture
fits, intervals, force spectrum, PCA and clustering.**

- **B1** `test_2dh_calculators.py`: a 2DH could bin curves in the wrong
  coordinates, include curves lacking the fit they need, or miscount the
  curves.
- **B2** `test_2dh_histogram_grid.py`: a 2DH could count wrongly, or every
  cached 2DH could be recomputed for nothing.
- **B3** `test_deflection_histogram.py`: population deflection histograms
  could be wrong, mix grids, or count a malformed stored row as a curve.
- **B4** `test_histogram_range_and_starts.py`: a histogram could hide values
  outside its range, cap the bins you ask for, or hold a starting guess fixed.
- **B5** `test_dist_fit_ci.py`: distribution-fit intervals could hold
  impossible values (a negative width, a fraction outside 0 to 1).
- **B6** `test_dist_fit_constraints.py`: a limit you set on a distribution
  fit could be ignored, or crossed by its interval.
- **B7** `test_ci_settings.py`: distribution-fit intervals, or the settings
  recorded with them, could change without notice.
- **B8** `test_ic_comparability.py`: AIC, AICc and BIC from the distribution
  fit and the mixture fit could stop being comparable.
- **B9** `test_gmm_fit_core.py`: the mixture fit could print an AICc the
  sample cannot support, or number its components inconsistently.
- **B10** `test_force_spectrum_core.py`: force-spectrum fits could report a
  wrong x_b, k_off or ΔG, or drop valid loading rates.
- **B11** `test_drift_fit.py`: drift and correlation results could find
  trends in pure noise, pair the wrong points, or export a band that cannot be
  redrawn.
- **B12** `test_pca_window.py`: PCA results could be wrong or weighted by
  curve size, and loading maps could crop the histogram grid.
- **B13** `test_clustering_session.py`: cluster labels could be stored and
  outlive their clusters, or change numbers between runs.
- **B14** `test_variable_registry.py`: plots, tables and criteria could read a
  variable from the wrong place, misalign curves, or show a wrong unit.
- **B15** `test_drop_ledger.py`: a window could lose curves without saying
  why, or mix up "not a hit" and "no fit"; the queue's time estimate could be
  wrong.
- **B16** `test_2dh_leaves_out_ensemble.py`: the 2D histograms could mix
  traces converted two ways (the ensemble invOLS for the fit, the trace's own
  for x and F), or leave them out without saying how many; a trace reverted to
  its own fit but still carrying an event map made under the ensemble could
  stay in, with a grid computed and saved for it.
- **B17** `test_invols_stats.py`: the invOLS mean, standard deviation,
  standard error or box counts the InvOLS window shows could be wrong.
- **B18** `test_invols_registry.py`: Transform InvOLS could be shown with a
  wrong name, unit or description, or under different names in different
  places.

**C. The catalog and its files: reading, qualifying, filtering, storing,
removing and moving them.**

- **C1** `test_curve_qualification.py`: damaged curves could be analysed or
  blamed on the wrong defect, and duplicate files counted twice.
- **C2** `test_note_keys.py`: spring constant, invOLS or pulling speed could
  be read from a look-alike field of the file, putting a wrong number in every
  force.
- **C3** `test_experimentalist_from_path.py`: adding data from a misnamed
  folder could create a new person, splitting one set of curves between two
  sets of criteria.
- **C4** `test_scan_progress.py`: a long scan could look hung, ignore Cancel,
  lose what it scanned, or count other than the catalog.
- **C5** `test_bulk_metadata.py`: bulk-editing sample details could overwrite
  files outside the selection, or fields not ticked.
- **C6** `test_metadata_columns.py`: a catalog made by an older version could
  lack a sample field, which then could not be filled in or filtered on.
- **C7** `test_file_filter_behaviour.py`: a filter could select or count the
  wrong files, and every result made on that selection would rest on them.
- **C8** `test_file_filter_and_scope.py`: the dashboard's filters could select
  files other than those shown, or count duplicates in their value lists.
- **C9** `test_path_pattern.py`: the dashboard's path search could select the
  wrong files, miss files, or stall on a large catalog.
- **C10** `test_scope.py`: the dashboard could count one set of files in its
  filter lists and analyse another.
- **C11** `test_remove_files.py`: removing analysis or files could delete
  other files' results, your hand-picked segments, or the curve files on disk.
- **C12** `test_repoint_data.py`: after moving data, repointing could lose
  analyses, move the wrong folder's files, or merge two entries.
- **C13** `test_catalog_version.py`: a catalog could be changed by the wrong
  app version, or upgraded without its backup.
- **C14** `test_db_borrowed.py`: a failed write could leave the catalog
  half-changed, or connections to it left open.
- **C15** `test_db_pragmas.py`: scans could become much slower, or stored
  results could point at files no longer in the catalog.
- **C16** `test_db_bulk_operations.py`: operations on many files at once could
  miss or double files beyond the first 800.
- **C17** `test_event_histogram_storage.py`: stored 2DH counts could come back
  changed, so every 2DH built from them would be wrong.
- **C18** `test_fits_are_not_stored.py`: a fit could be saved to the catalog
  and come back later for a population that has since changed, or an old
  catalog could keep the tables of fits an earlier version stored.
- **C19** `test_invols_catalog.py`: the upgrade to catalog version 3 could
  lose or mis-fill a file's own invOLS, or a file could count as up to date
  after its invOLS changed, or fail to count as up to date once analysed under
  its applied ensemble.
- **C20** `test_catalog_upgrade_path.py`: an upgrade that fails half-way could
  leave the catalog at an in-between version and overwrite the only backup of
  the original.
- **C21** `test_invols_store.py`: applying or reverting an ensemble invOLS
  could change other files than those in the window, or a trace's invOLS
  could be said to come from somewhere other than where it did; an own fit
  made by an older version of the code could count as current and enter an
  ensemble mean.
- **C22** `test_day_states.py`: the date picker could colour a day by the wrong
  freshness, for instance stale for a file analysed under its applied ensemble
  invOLS, or fresh after that ensemble was reverted.

**D. Criteria and settings: who decides which settings are in force, and the
values you type.**

- **D1** `test_analysis_params.py`: a computation could use values other than
  those shown on screen, or a profile could load wrong thresholds.
- **D2** `test_parameter_set_in_force.py`: a window or the analysis could
  compute with a mix of two people's settings.
- **D3** `test_profile_defaults.py`: a person who never set a value could get
  a value from the code instead of the lab default.
- **D4** `test_profile_isolation.py`: changing one person's settings could
  change another's, or a newcomer could inherit the previous person's values.
- **D5** `test_criteria_gate_policy.py`: curves could be judged hit or non-hit
  by the wrong person's bounds, a cleared bound, or despite a missing value.
- **D6** `test_criteria_isolation.py`: one person's bound could change
  another's, or a mixed queue could be judged by several people's criteria.
- **D7** `test_criteria_migration.py`: opening an older catalog could move
  curves between hit and non-hit, or lose a person's bounds.
- **D8** `test_criteria_migration_rerun.py`: that upgrade could be left half
  done after a failure, or run twice.
- **D9** `test_criteria_dialog.py`: dragging a criterion could fail to save
  it, or show a bound other than the stored one.
- **D10** `test_gate_is_visible_on_the_dashboard.py`: the dashboard could hide
  which criteria are cutting the data.
- **D11** `test_variable_window.py`: the variable window could save reversed
  bounds, or store a bound other than the one shown.
- **D12** `test_numeric_ui.py`: a box could show one value while storing
  another, step in jumps, or show a real measurement as zero.

**E. Windows: what you see on screen.**

- **E1** `test_windows_open.py`: a window or dialog could fail to open, open
  empty, or open too large for a laptop screen, on a catalog of analysed
  curves; each window is measured at the text size drawn here and, on Linux,
  with text 2.25 times as wide, as Windows draws it.  The height is also measured
  with wrapping rows and labels wrapped; the WLC viewer, Isoforce viewer,
  InvOLS and Add data windows must draw nothing over or clipped at their
  opening size and their smallest; the session header must scale with the
  text and be kept whole in every window that shows it; stepping through the
  curves must not move the viewers' buttons; the WLC manual row's controls
  must stay put when its status text changes; and the reserved width of a
  file-name label must hold the widest name in pixels; the Class line plot
  and Variable windows must also fit at 2.25 times as wide, draw nothing over
  or clipped, and keep their buttons at the same x when a file name or a
  readout changes; the InvOLS window must open no larger than the screen
  allows or it needs, so its bottom never lands below a laptop screen; with a
  mean chosen, a box drawn and its longest texts showing it must stay no taller
  than the screen, and it must settle to its real minimum height when layout
  changes are pending as it is first shown.
- **E2** `test_rawcurve_window.py`: the curve viewer could show the wrong
  curve, hide its errors, or draw held curves as empty plots.
- **E3** `test_class_lineplot_window.py`: the non-events window could show the
  wrong curves, or count a deflection histogram twice.
- **E4** `test_decomposition_window_interactions.py`: a decomposition control
  could move without saving or redrawing, the invOLS shaded region could
  cover other samples than the fit uses, the drag tip could reach the InvOLS
  window's boxes, or an applied ensemble could hide the bands or name the
  wrong InvOLS.
- **E5** `test_mean_curve_window.py`: the mean curve could sit off the bin
  centres, or overlays change colour.
- **E6** `test_explore_events_drop_reasons.py`: Explore Events could drop
  curves without saying why, or plot and export other curves than it reports.
- **E7** `test_isoforce_empty_message.py`: with no curve for Isoforce, the
  message could fail to say whether the other population has some.
- **E8** `test_navigation_links.py`: the "Go to:" buttons could open the wrong
  curve.
- **E9** `test_navigator_mirror.py`: play controls in two windows could
  disagree, reset your speed limit, or jump back instead of going forward.
- **E10** `test_dash_sections.py`: collapsing and expanding dashboard
  sections could push one off screen.
- **E11** `test_dashboard_close.py`: closing the dashboard could lose the
  queue without asking, or leave windows running.
- **E12** `test_cutoff_choices.py`: the cutoff slider could offer a cutoff
  that crashes the filter, or show a value other than the stored one.
- **E13** `test_plot_ranging.py`: a confidence band or one large peak could
  squash a plot so the part you read is unreadable.
- **E14** `test_qt_utils.py`: a window could open larger than the screen, or a
  panel look empty while values exist.
- **E15** `test_window_sizing.py`: a window could open off screen, fail to
  open, or clip the numbers in its boxes on another screen.
- **E16** `test_si_units.py`: an axis could read "knm" or another wrong unit,
  or a plot line show raw markup.
- **E17** `test_palette.py`: two colours on one plot could look the same,
  especially to a colour-blind reader.
- **E18** `test_colours_carry_their_meaning.py`: a verdict could have no row
  colour, status text be too pale to read, lists and tables show a selection
  differently, or a cluster change colour from window to window.
- **E19** `test_sample_marks.py`: the dots/line switch could miss some traces,
  or forget your choice.
- **E20** `test_signals_blocked.py`: a box could stay dead after the app fills
  it in, or the app's own update could count as your change.
- **E21** `test_variable_descriptions.py`: a variable or a control could be
  offered with no explanation of what it is.
- **E22** `test_roi_onset_hysteresis.py`: the hysteresis band could be hidden,
  drawn at the wrong place, limited by the onset threshold, saved under the
  wrong person, or ignored by the computation.
- **E23** `test_invols_fit_controls.py`: the invOLS offset and window boxes
  could save one value and show another, or disagree between the curve view
  and the InvOLS window; the curve view's "InvOLS in use" label could name the
  wrong value or source, or hide a failure.
- **E24** `test_invols_plot.py`: the InvOLS plot could draw a trace at the
  wrong time or value, lose an outlier off the axis, or show a trace fitted
  under old settings as current.
- **E25** `test_invols_plot_interaction.py`: a box drawn on the InvOLS plot
  could select other traces than those under it, or a click open another
  trace than the one clicked.
- **E26** `test_invols_window.py`: the InvOLS window could show a readout
  other than the chosen traces give, or Apply write another value, or to
  other traces, than it says.
- **E27** `test_invols_window_fixes.py`: faults found when the InvOLS window
  was reviewed could come back: names or units not from the registry, the
  plot and readout counting different traces, a box kept across scopes, one
  double click writing two groups, an Apply error going unseen; a catalog
  error inside one of its slots could escape and abort the program instead of
  showing on the status line and going to the crash log.
- **E28** `test_dashboard_invols.py`: the dashboard could open a second
  InvOLS window, show a wrong "InvOLS source", leave the queue stale after
  Apply, or the InvOLS window and the curve view could stop following each
  other's fit settings, the curve view's pink band included; the InvOLS
  window could go on showing one person's parameter set after the queue
  changed to another's.

**F. Exports: what leaves the app.**

- **F1** `test_export_convention.py`: an export could leave without a record
  of its curves and settings, overwrite another, or claim parts it never
  wrote.
- **F2** `test_gmm_export.py`: the mixture export could be incomplete,
  unreadable as JSON, or number its components differently from the screen.
- **F3** `test_plot_window_labels_and_exports.py`: plot windows could show
  wrong labels or units, or exports lose their title, caption or curves.
- **F4** `test_roi_segment_fit_outcome.py`: the ROI and segment export could
  lose each segment's fit outcome.
- **F5** `test_scope_in_report_manifest.py`: the classification report could
  fail to record which filters selected its files.
- **F6** `test_sklearn_version.py`: PCA and clustering exports could name the
  wrong scikit-learn version.
- **F7** `test_version_is_current.py`: exports could name a version older than
  the released one.

**G. Errors are shown: a failure reaches the screen and the crash log, and
never looks like an empty result.**

- **G1** `test_no_silent_broad_except.py`: a failure could be caught and
  hidden, leaving a normal-looking empty screen and nothing in the log.
- **G2** `test_window_errors_are_shown.py`: a window could show "No curve" or
  an empty result when something failed.
- **G3** `test_error_messages_stay_visible.py`: a failure message could be
  overwritten at once, or a later success still look like an error.
- **G4** `test_report_handled.py`: a caught error could be shown but not
  logged, or logged but not shown.
- **G5** `test_errors_caught_or_logged.py`: a bug could pass for "no fit" or
  "no value", or an expected failure could crash the app.
- **G6** `test_zero_persistence_length_and_closed_windows.py`: a fit with zero
  persistence length, or a window closed mid-update, could crash the app.
- **G7** `test_crashlog.py`: a crash could leave no trace in crash.log, or a
  crashed run look like a clean exit.

**H. The app as a whole: starting, packaging, tools.**

- **H1** `test_names_are_imported.py`: a window could crash the moment you
  open it or click a control, because of a missing import.
- **H2** `test_frozen_build.py`: the packaged app could stamp results with a
  wrong code version, or miss its bundled files.
- **H3** `test_xpra_session_lifecycle.py`: a run without a screen could leave
  its remote display holding memory after exit.
- **H4** `test_build_catalog.py`: a test catalog built with an older version's
  code could analyse nothing, or the wrong curves, so comparisons mislead.

**T. Test helpers: files the tests use, and the tests of those helpers.**

- **T1** `conftest.py`: points the app's default catalog at a folder that does
  not exist, so no test of an ordinary run can open yours; builds the shared
  test catalog.
- **T2** `test_catalog_fixture.py`: a test could open your catalog, or the
  shared test catalog start from wrong data.
- **T3** `curve_factory.py`: makes the synthetic curves, and two malformed
  ones (no contact, no snap-off) kept outside the recorded set.
- **T4** `test_curve_factory.py`: the synthetic curves could show nothing to
  detect, so the tests that use them would check nothing.
- **T5** `recorded_curve_results.py` and `snapshots/recorded_curve_results.json`:
  compute and hold the recorded results A21 compares with.
- **T6** `fakeworker.py`: a stand-in for the analysis worker, for windows that
  need one.
- **T7** `tmpdirs.py`: temporary folders that are removed after the run.
- **T8** `checkstyle.py`: turns each `check(...)` of the story-style files into
  its own reported test.
- **T9** `laptop_screen.py`: the smallest screen every window must fit,
  1440 × 900 px, and how E1 and E15 measure a window against it;
  `WINDOWS_TEXT_SCALE` (2.25) and `text_scaled` make text that much wider
  while E1 builds and measures a window; it also measures the height a
  window needs with its rows and labels wrapped, and what a window squeezes.
- **T10** `catalog_v1.py`: builds a version-1 catalog by hand, so the upgrade
  tests (C19, C20) start from the old layout, not from today's code.
- **T11** `invols_synth.py`: catalogs of files with instrument invOLS values,
  per-curve slopes and times, and a synthetic curve of known contact slope,
  for the invOLS tests.
- **T12** `invols_gui_synth.py`: the four-file catalog and the readers the
  InvOLS window and dashboard tests use to see a window as you do.
- **T13** `invols_plot_synth.py`: builders, readers and real mouse events for
  the InvOLS plot tests (E23, E24).

## R. Tests that read the app's source

These read the code as text instead of running it. Each guards something you
would meet; the first three are your rules.

- **R1 No hidden parameter**: the parameters a computation uses are the ones
  shown, and every export carries its settings. D1 (two tests), D2 (one
  test), D12 (keyboard entry and dragged lines), B4 (bin count), F1 (checks
  (a), (e), and the interval settings of (f)).
- **R2 Errors are shown**: G1 (whole file), G2 (first half), G3 (two
  "premise" tests), G4 (one test), G6 (one test).
- **R3 Your catalog is never opened by a test**: T1 and T2 run, they do not
  read the source. The four real builds of H4 read your catalog, read-only,
  and only when asked for (see Running it).
- **R4 Something else you would meet**: H1 (a crash), E15 (checks (a) and
  (b)), C1 (every curve type has an analysis and a view; no folder is skipped
  for its name), C13 (every curve type can be selected), B13 (a cluster label
  is never stored), B15 (checks (a), (f) and (h)), B11 (no log scale is
  offered), B4 (no fit parameter is held fixed), D12 (arrow steps never
  grow), A20 (the sample rate is stored unrounded), E16 (no markup on plot
  lines), E19 (every data trace can switch), E21 (hover text of the segment
  selector and of the decomposition controls), E18 (check (d)), F1
  (the band's columns in (f)), E22 (the curve view builds no invOLS box of
  its own), A24 (every cache key names the invOLS divisor), A23 (the 2DH
  conversion is the same as on main).

## Known

Tests marked as expected to fail still run. The summary counts them as
"xfailed", or as "xpassed" when they pass.

- A21 and T4: the case `two_outer_events/muggeo_segmented` can fail on another
  computer with no change to the code, because rounding in the last digits of
  the deflection can decide whether its first segment gets a Muggeo fit. On
  Windows it gets none, so these two tests expect a failure there.

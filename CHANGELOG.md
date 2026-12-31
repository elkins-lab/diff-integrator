# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- On Python 3.14, NumPy 2.3.2 or later is now required. Older versions do not support Python 3.14 and can silently overwrite arrays that are still in use, giving wrong results ([numpy/numpy#28681](https://github.com/numpy/numpy/issues/28681)).

### Changed
- CI no longer tests NumPy 2.2.6 on Python 3.14, a combination NumPy does not support.

## [0.1.2] - 2026-06-29

### Added
- Core API Reference documentation pages for:
  - `diff_integrator.loss` (LossTerm, JointLoss)
  - `diff_integrator.optimizer` (IntegrativeRefiner, EarlyStopping)
  - `diff_integrator.schedules` (ExponentialDecaySchedule, LinearSchedule, CosineAnnealingSchedule)

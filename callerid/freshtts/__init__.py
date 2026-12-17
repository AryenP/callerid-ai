"""Fresh-TTS attack set: spoofed speech from current open-weight zero-shot TTS systems the detector never saw.

``backends`` wraps each system behind one interface, ``build_set`` generates and channels the audio, ``protocol``
reads the result in the repo-wide schema. See SYSTEMS.md for the systems, their licences and their venvs.
"""

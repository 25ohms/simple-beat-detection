# Plan

## Goal:
- Create a simple and fast python service that can take audio input in realtime and provide a fast accessible state dictionary (through JSON) that provides BPM information and other trigger events in a song.

## Specifications:
- Be able to list and provide an audio input source. If nothing is provided, by default use the one the system is currently using.
- Be able to provide information regarding sample rates and buffer window size, but keep a default one that is best optimized for this purpose
- Be able to create a replicable environment, so create a new conda environment to test this out in and make a `requirements.txt` file. Make sure that the requirements are not too strict in order to make it inclusive for other existing conda environments. Common dependencies you may need are librosa, torchaudio, numpy.
- Be able to take the realtime input from the buffer, use existing library api methods (if possible) to find BPM information in realtime.
- Be able to take the realtime input from the buffer, create more rich metadata to identify trigger states of when a song section has changed, or what that section is. Use naive labeling.
- Be able to output this into a state dictionary (JSON if possible) that updates in realtime so that it can be accessible for other applications to use this information.
- Modify the `README.md` to contain instructions of usage.


## Constraints
- Make the project as generally usable as possible. Do not constrain to only one operating system.
- Do not provide any methodology of importing a song and creating the JSON after. It needs to be realtime.
- Explore all existing api methods that work with realtime audio to provide information and what they require as input before trying to come up with your own system.
- Keep directory structure organized.

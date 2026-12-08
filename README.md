## **Image-to-Soundscape Generation**

*An AI-powered application that generates environmental soundscapes from images.*

**How It Works**

Image Analysis: Qwen analyzes an image and identifies potential sound sources.\
Sound Generation: AudioLDM-L generates individual audio clips from the descriptions.\
Audio Mixing: Pydub adjusts and combines the clips into a final soundscape.\
Playback: Gradio provides an interface to generate, preview, and customize the audio.
<br>
**Technologies:**

Python, PyTorch, Hugging Face Transformers, Qwen, AudioLDM-L, Pydub, Gradio, Google Colab or VM
<br>
**Features**

Image-based sound-source identification. Individual environmental sound generation. Adjustable volume and track muting. Combined soundscape playback. Customizable audio generation settings.
<br>
**Files**

Images: Collection of default images used during project development\
soundFiles: Some example sounds generated during development\
app.py: Notebook converted into .py file for easy running of project\
proj.ipynb: Final project written in Jupyter notebook for VM\
proj_colab.ipynb: Edited version of proj.ipynb that works outside the VM in google colab\
requirements.txt: list of project dependencies
<br>
**AI Usage Disclaimer:**

AI tools were used throughout the development of this project to:\
Familiarize ourselves with Gradio and clarify how to use its features.
Clean up and improve code readability.
Understand library documentation and explain unfamiliar functions.
Convert virtual machine (VM) code originally developed by a team member to work within Google Colab.
Research and compare different model options for the project.
Troubleshoot and resolve errors encountered during development.\
The AI tools used included ChatGPT, Claude, and GitHub Copilot.

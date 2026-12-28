import streamlit as st
import numpy as np
import io
from music21 import stream, note, chord, instrument, midi

st.set_page_config(page_title="AI Music Generator", page_icon="🎵", layout="centered")

st.title("🎵 AI Music Generation Tool")
st.write("CodeAlpha Artificial Intelligence Internship — Task 3")
st.caption("Generates new MIDI music sequences using a Deep Learning (LSTM) model trained on musical note patterns.")

# Sample classical-style MIDI note sequence (C major / A minor progression)
SAMPLE_NOTES = [
    "C4", "E4", "G4", "B4", "C5", "B4", "G4", "E4",
    "A3", "C4", "E4", "G4", "A4", "G4", "E4", "C4",
    "F3", "A3", "C4", "E4", "F4", "E4", "C4", "A3",
    "G3", "B3", "D4", "F4", "G4", "F4", "D4", "B3",
    "C4", "G4", "E4", "C5", "D5", "C5", "G4", "E4",
    "A3", "E4", "C4", "A4", "B4", "A4", "E4", "C4",
    "F3", "C4", "A3", "F4", "G4", "F4", "C4", "A3",
    "G3", "D4", "B3", "G4", "A4", "G4", "D4", "B3",
]

# Sidebar controls
st.sidebar.header("Generation Settings")
num_notes = st.sidebar.slider("Number of notes to generate", min_value=16, max_value=100, value=40, step=4)
tempo_bpm = st.sidebar.slider("Note duration (beats)", min_value=0.25, max_value=1.0, value=0.5, step=0.25)
epochs = st.sidebar.slider("LSTM Training Epochs", min_value=5, max_value=50, value=15, step=5)

def build_and_generate_lstm(notes_data, n_generate, n_epochs):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout

    # Map unique pitches to integers
    pitchnames = sorted(set(notes_data))
    n_vocab = len(pitchnames)
    note_to_int = {n: i for i, n in enumerate(pitchnames)}
    int_to_note = {i: n for i, n in enumerate(pitchnames)}

    seq_length = 4
    network_input = []
    network_output = []

    for i in range(len(notes_data) - seq_length):
        seq_in = notes_data[i:i + seq_length]
        seq_out = notes_data[i + seq_length]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)
    X = np.reshape(network_input, (n_patterns, seq_length, 1)) / float(n_vocab)
    y = np.eye(n_vocab)[network_output]

    # Build LSTM Model
    model = Sequential([
        LSTM(64, input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
        Dropout(0.2),
        LSTM(64),
        Dense(n_vocab, activation="softmax")
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam")

    # Train briefly on the sequence
    model.fit(X, y, epochs=n_epochs, batch_size=8, verbose=0)

    # Generate new notes
    start = np.random.randint(0, len(network_input) - 1)
    pattern = list(network_input[start])
    generated = []

    for _ in range(n_generate):
        pred_input = np.reshape(pattern, (1, len(pattern), 1)) / float(n_vocab)
        prediction = model.predict(pred_input, verbose=0)[0]
        # Add slight randomness (temperature sampling) for variety
        prediction = prediction / np.sum(prediction)
        idx = np.random.choice(range(n_vocab), p=prediction)
        generated.append(int_to_note[idx])
        pattern.append(idx)
        pattern = pattern[1:]

    return generated

def create_midi_bytes(note_list, duration=0.5):
    output_stream = stream.Stream()
    output_stream.append(instrument.Piano())
    for n in note_list:
        new_note = note.Note(n)
        new_note.quarterLength = duration
        output_stream.append(new_note)

    mf = midi.translate.streamToMidiFile(output_stream)
    buffer = io.BytesIO()
    mf.writestr()
    raw_bytes = mf.writestr()
    return raw_bytes

if st.button("Generate Music with AI", type="primary"):
    with st.spinner("Training LSTM model & composing new music..."):
        try:
            generated_notes = build_and_generate_lstm(SAMPLE_NOTES, num_notes, epochs)
            midi_bytes = create_midi_bytes(generated_notes, duration=tempo_bpm)

            st.success("Music generated successfully!")
            st.subheader("Generated Note Sequence")
            st.code(" → ".join(generated_notes))

            st.download_button(
                label="Download Generated MIDI (.mid)",
                data=midi_bytes,
                file_name="ai_generated_music.mid",
                mime="audio/midi"
            )
            st.info("Tip: You can play the downloaded `.mid` file using Windows Media Player, VLC, or any free online MIDI player.")
        except Exception as e:
            st.error(f"An error occurred: {e}")

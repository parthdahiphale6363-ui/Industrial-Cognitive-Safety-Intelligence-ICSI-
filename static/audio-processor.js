class AudioVADProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // Use 48000 as a safe default for buffer calculations. We'll recalculate dynamically just in case.
    // 4 seconds buffer, 1 second overlap.
    const sr = typeof sampleRate !== 'undefined' ? sampleRate : 48000;
    this.bufferSize = sr * 4;
    this.overlapSize = sr * 1; 
    this.buffer = new Float32Array(this.bufferSize);
    this.pointer = 0;
    this.energyThreshold = 0.005; // RMS threshold for speech
    this.isRecording = false; // Will trigger when active
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    
    const channelData = input[0];
    for (let i = 0; i < channelData.length; i++) {
      this.buffer[this.pointer] = channelData[i];
      this.pointer++;
      
      if (this.pointer >= this.bufferSize) {
        // Evaluate chunk for VAD
        let energy = 0;
        for (let j = 0; j < this.bufferSize; j++) {
          energy += this.buffer[j] * this.buffer[j];
        }
        const rms = Math.sqrt(energy / this.bufferSize);
        
        if (rms > this.energyThreshold) {
          // Send to main thread
          const audioChunk = new Float32Array(this.buffer);
          const sr = typeof sampleRate !== 'undefined' ? sampleRate : 48000;
          this.port.postMessage({ type: 'audio-chunk', data: audioChunk, sampleRate: sr });
        }
        
        // Shift buffer for 1s overlap
        const remaining = this.bufferSize - this.overlapSize;
        this.buffer.copyWithin(0, remaining, this.bufferSize);
        this.pointer = this.overlapSize;
      }
    }
    return true;
  }
}

registerProcessor('audio-vad-processor', AudioVADProcessor);

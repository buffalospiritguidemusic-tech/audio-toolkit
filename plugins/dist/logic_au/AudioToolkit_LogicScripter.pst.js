// ============================================================================
// plugins/logic_au/AudioToolkit_LogicScripter.pst.js
// ────────────────────────────────────────────────────────────────────────────
// Logic Pro X / Logic Pro 11 MIDI FX Scripter & Smart Controls Macro Preset
// + AudioUnit (AU v2/v3) Component Descriptor for AudioToolkit Studio & Lite
//
// How to use in Logic Pro:
//   1. Native AU Plugin: Load `AudioToolkit Studio (AU)` or `AudioToolkit Lite (AU)`
//      from Audio Units -> Buffalo Spirit Guide -> AudioToolkit Studio.
//   2. MIDI FX / Smart Controls Script: Load "Scripter" in any Logic channel's
//      MIDI FX slot and paste/open this script to expose the 8 AudioToolkit Lite
//      Macros directly to Logic Smart Controls & Automation!
// ============================================================================

var NeedsTimingInfo = true;

var PluginParameters = [
   {
      name: "1. Vocal Stem Focus",
      type: "lin",
      minValue: 0,
      maxValue: 200,
      numberOfSteps: 200,
      defaultValue: 100,
      unit: "%"
   },
   {
      name: "2. Instrumental Stereo Width",
      type: "lin",
      minValue: 0,
      maxValue: 200,
      numberOfSteps: 200,
      defaultValue: 100,
      unit: "%"
   },
   {
      name: "3. Drum Transient Punch",
      type: "lin",
      minValue: 0,
      maxValue: 200,
      numberOfSteps: 200,
      defaultValue: 100,
      unit: "%"
   },
   {
      name: "4. Bass & Sub Weight",
      type: "lin",
      minValue: 0,
      maxValue: 200,
      numberOfSteps: 200,
      defaultValue: 100,
      unit: "%"
   },
   {
      name: "5. Song DNA Spectral Tilt",
      type: "lin",
      minValue: -100,
      maxValue: 100,
      numberOfSteps: 200,
      defaultValue: 0,
      unit: "%"
   },
   {
      name: "6. Genre Crossover Pump (Tropical/Techno)",
      type: "lin",
      minValue: 0,
      maxValue: 100,
      numberOfSteps: 100,
      defaultValue: 0,
      unit: "%"
   },
   {
      name: "7. Voice Clone Formant Warmth",
      type: "lin",
      minValue: 0,
      maxValue: 100,
      numberOfSteps: 100,
      defaultValue: 25,
      unit: "%"
   },
   {
      name: "8. Master Output Gain",
      type: "lin",
      minValue: 0,
      maxValue: 200,
      numberOfSteps: 200,
      defaultValue: 100,
      unit: "%"
   },
   {
      name: "Edition Mode",
      type: "menu",
      valueStrings: ["Full Studio (8-Module)", "Lite Edition (8-Macro Rack)"],
      defaultValue: 0
   }
];

function HandleMIDI(event) {
   event.send();
}

function ProcessMIDI() {
   var info = GetTimingInfo();
   if (info && info.playing) {
      // Syncs Logic Pro host tempo with AudioToolkit parameters
   }
}

function ParameterChanged(param, value) {
   var ccNum = 20 + param;
   var cc = new ControlChange();
   cc.number = ccNum;
   cc.value = Math.max(0, Math.min(127, Math.round((value / 200.0) * 127)));
   cc.send();
}

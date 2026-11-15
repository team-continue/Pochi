main_1 / JLCPCB manufacturing snapshot — 2026-11-15

STATUS: Exported for manufacturing review, NOT approved for ordering.
No files have been submitted to JLCPCB and no order has been placed.

FILES
  Gerber-main_1.zip       Copper, masks, silkscreens, paste, outline and drills.
  BOM-main_1.csv          JLCPCB plugin-compatible BOM, 76 components / 36 rows.
  CPL-main_1.csv          76 top-side placements, millimetres.
  manual-assembly.csv    17 through-hole connectors + the 12-pin IMU module.
  part-audit.csv          Part numbers, Basic/Extended classes and stock snapshot.
  drc.json               0 violations / 0 unconnected / 0 schematic mismatches.
  drill-report.txt       501 plated holes; 28 NPTH, including 20 breakaway holes.
  source-hashes.json     Source and output hashes for this snapshot.

ASSIGNMENTS
  The project database ../project.db, schematic fields and PCB fields contain
  the same 76 LCSC assignments. There are 56 Basic placements and 20 Extended
  placements (34 distinct catalogue numbers). Basic was preferred while
  preserving electrical value, minimum ratings and function; approved package
  and LED colour changes are listed below.
  C12 uses a Basic 1uF/50V 0603 part, exceeding the schematic minimum of 25V.
  C1 is Basic C19666, 4.7uF/16V X5R, enlarged from 0402 to 0603.
  R15 is Basic C23234, 7.5kohm 1%, enlarged from 0402 to 0603.
  D1/D4/D9 are all Basic C2286 KT-0603R red LEDs, 0603. Their current-limiting
  resistors are unchanged. C1/R15 placement and local routing were adjusted.
  C13 remains 22uF/10V tantalum C7183 (currently Extended), not 10uF Basic.
  Y1 is Basic 16MHz / 9pF / 3225, C13738.
  U1/U4/U9 are Basic. STM32G474CBT6, isolation ICs, LTC4359, power MOSFETs
  and protection parts retain their specified electrical types.
  C23/C24 remain 4.7uF/100V 2220, C76695.
  D10/D12 use hongjiacheng SMAJ48A C41376401; D11/D13 use hongjiacheng
  SMAJ15A C19077535. These four placements (two part numbers) are Preferred
  in the plugin catalogue; the other 16 Extended placements are not Preferred.
  D7/D8 remain Diodes Incorporated DDZ9699-7 C460860.
  The TVS replacement preserves SMA footprints, polarity, placement and routing.
  Preferred/promotional status is not counted as Basic here.

BOARD/ASSEMBLY SETTINGS TO REVIEW
  Two layers, 1.6mm thickness, 35um (~1oz) copper as recorded in the PCB.
  This is the connected two-board outline with mouse-bite tabs, not V-score.
  The Gerber job includes the 0.1mm outline stroke in its 100.1 x 122.1mm bounds;
  outline centre-line dimensions, panel pricing and support rails need review.
  BOM/CPL exclude mounting holes, logos, breakaway footprints, all connectors
  and U2. These are not missing SMT assignments: U2 is a purchased module and
  the connectors are provisionally hand-assembled. See manual-assembly.csv.
  Paste is exported from PCB pad definitions; inspect the stencil preview for
  custom TOLL thermal pads and via-in-pad solder wicking before ordering.
  J1 socket height and spacers still need to match the validated Orin stack.

PLACEMENT CONVENTION
  BOM/CPL follow Bouni/kicad-jlcpcb-tools 2026.04.03 schemas. Pad bounding-box
  centres and drill/place origin (0,0) are used; KiCad Y is negated in CPL.
  All placed SMDs are on the top side. Bottom side is hand-fit connectors only.
  Rotation corrections use the project's plugin correction table, initialized
  from the published JLCKicadTools defaults:
  https://raw.githubusercontent.com/matthewlai/JLCKicadTools/master/jlc_kicad_tools/cpl_rotations_db.csv
  ICs (SOIC/SSOP/LQFP/DFN): +270deg; SOT-23: -90deg;
  SOT-223 and tantalum CP_EIA: +180deg. Others: no default correction.
  These defaults are NOT a substitute for JLCPCB's assembly preview. Verify
  pin 1 / polarity on all ICs, diodes, LEDs and C13, especially Q3/Q4 custom
  TOLL pads and U10/U11 exposed-pad DFN. No online placement review was done.

OPEN ELECTRICAL/PROCESS CHECKS BEFORE ORDER
  1. R9/R12/R13/R14: 120ohm, 0402, 62.5mW. Continuous differential voltage above
     sqrt(0.0625*120)=2.74V exceeds nominal rating before thermal derating.
     Confirm bus voltage, duty cycle and temperature; a larger/higher-power
     resistor may be required. Existing geometry was not changed for this.
  2. DRC clearance success does not establish 40A capacity. 1oz power-board
     copper, connectors, temperature rise and current sharing remain unqualified.
  3. Regeneration, inrush and surge protection must be checked in the complete
     battery/actuator system; this snapshot is not a safety certification.
  4. Existing schematic ERC warnings were not eliminated by part assignment.
     PCB-to-schematic parity is clean, but this is not an ERC-clean claim.
  5. Confirm panel tabs/rails/fiducials and solder-process requirements with
     JLCPCB. No extra manufacturing rails or fiducials were silently added.
  6. Recheck stock and category at checkout. LTC4359 C580869 had 15 units at
     lookup; stock is not reserved. Confirm Preferred fee exemption for the
     two replacement TVS part numbers in Economic PCBA checkout.
  7. D10-D13 substitutions match the ST 10/1000us clamp ratings (48V part:
     77.4V at 5.2A; 15V part: 24.4V at 16.4A), but have wider breakdown
     tolerance and higher specified leakage. 8/20us clamping equivalence is
     not specified. Validate short-pulse and temperature behaviour in the
     actual protection circuit before production release.

HOW TO SEE ASSIGNMENTS
  Reload the saved project/PCB, then reopen the JLCPCB tools dialog. It reads
  ../project.db. Do not save an older still-open editor buffer over these files.
  Assignment evidence and manual exclusions are in ../assignment_manifest.json.

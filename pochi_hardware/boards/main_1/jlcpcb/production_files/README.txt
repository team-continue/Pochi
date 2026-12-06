main_1 / JLCPCB manufacturing snapshot — 2026-11-16

STATUS: Exported for manufacturing review, NOT approved for ordering.
No files have been submitted to JLCPCB and no order has been placed.

FILES
  Gerber-main_1.zip       Copper, masks, silkscreens, paste, outline and drills.
  BOM-main_1.csv          JLCPCB plugin-compatible BOM, 76 components / 34 rows.
  CPL-main_1.csv          76 top-side placements, millimetres.
  manual-assembly.csv    17 through-hole connectors + the 12-pin IMU module.
  part-audit.csv          Part numbers, Basic/Extended classes and stock snapshot.
  drc.json               0 violations / 0 unconnected / 0 schematic mismatches.
  drill-report.txt       508 plated holes; 19 NPTH: 8 mounting, 8 breakaway, 3 tooling.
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
  R9/R12/R13/R14 are Basic C17437, 120ohm 1%, 0805, 125mW (not 250mW).
  Their footprints, local routes and via positions were updated. R9 moved
  0.45mm down and C18/C19/C20 moved 0.6mm down for assembly clearance.
  Local 5VP links remain 0.4mm; signal tracks remain 0.2mm. No vias overlap
  the four resistor pads or the three moved capacitor pads.
  D1/D4/D9 are all Basic C2286 KT-0603R red LEDs, 0603. Their current-limiting
  resistors are unchanged. C1/R15 placement and local routing were adjusted.
  C13 remains 22uF/10V tantalum C7183 (currently Extended), not 10uF Basic.
  Y1 is Basic 16MHz / 9pF / 3225, C13738.
  U1/U4/U9 are Basic. STM32G474CBT6, isolation ICs, LTC4359, power MOSFETs
  and protection parts retain their specified electrical types.
  C23/C24 are HUI JU NC2220B475K101CEMN, C784420 (Extended), replacing
  the short-stock TDK C76695. Rating stays 4.7uF/100V X7R +/-10%, 2220.
  Package/placement/routing are unchanged. The catalogue provides no
  part-specific DC-bias curve: effective C >=1.5uF at worst-case operating
  voltage/temperature/tolerance still needs confirmation before release.
  All 16 C1525 capacitors now use Value=100n (not 100n/16V or 0.1u);
  their 16V X7R part assignments are unchanged and form one BOM row.
  D10/D12 use hongjiacheng SMAJ48A C41376401; D11/D13 use hongjiacheng
  SMAJ15A C19077535. These four placements (two part numbers) are Preferred
  in the plugin catalogue; the other 16 Extended placements are not Preferred.
  D7/D8 remain Diodes Incorporated DDZ9699-7 C460860.
  The TVS replacement preserves SMA footprints, polarity, placement and routing.
  Preferred/promotional status is not counted as Basic here.

BOARD/ASSEMBLY SETTINGS TO REVIEW
  Two layers, 1.6mm thickness, 35um (~1oz) copper as recorded in the PCB.
  ORing is nested inside the HAT opening, connected by two upper side tabs.
  Overall outline is 99.7 x 79.0mm; including the 0.1mm outline stroke, the
  exported bounds are 99.8 x 79.1mm. No external manufacturing rails included.
  TH1/TH2/TH3 are 1.152mm non-plated tooling holes at three HAT corners,
  with 0.148mm solder-mask expansion (1.448mm opening), excluded from BOM/CPL.
  Locations: (210.5,49), (296,49), (204,122)mm. Existing routes and component
  positions are unchanged. No tooling holes were added to the removable ORing.
  Reference: https://jlcpcb.com/help/article/how-to-add-tooling-holes-for-pcb-assembly-order
  Each tab has ONE row of FOUR 0.6mm NPTH mouse-bite holes at 0.95mm pitch.
  Tab width is 4.05mm rather than 5mm. Hole-to-hole edge gap remains 0.35mm.
  Rounded copper keepout bounds are 1.2 x 4.65mm rather than 2 x 6mm,
  maintaining at least 0.3mm copper clearance from the hole edges and
  0.6mm from the break-line centre. Both copper layers remain excluded.
  The global 0.5mm routed-edge clearance rule is unchanged.
  Four holes are fewer than JLCPCB's typical 5-8-hole examples; confirm tab
  strength/handling and acceptance with the fabricator before ordering.
  Hole/copper clearance reference: https://jlcpcb.com/blog/pcb-mouse-bites
  The minimum routed gap is 1.6mm with rounded ends; this is NOT V-score.
  ORing retains its rounded 70 x 40mm outline and all original fixing holes.
  The rejected 5mm left recess / projecting HAT tongue has been removed.
  The smooth HAT opening is brought 0.4mm closer on both sides and below.
  CAN3 bypasses J8 on the left, H on F.Cu and L on B.Cu. Most of the route
  overlaps; local offsets avoid LED/5VP crossings. The length-tuning hump
  beside J8 has been removed as requested; CAN3 planar length mismatch is
  approximately 1.64mm after the 0805 fanout update (not 0.02mm).
  5VP changes layers using two vias.
  CAN1/2 move inward, leaving a continuous GNDD strip beside J8; 0.3mm drill /
  0.6mm diameter stitching vias connect the ground on both sides.
  The J8 corner now continues inward along straight 45-degree segments,
  without a V-shaped return. Both CAN1/2 are rerouted through to their
  transceivers to preserve the ground corridor on F.Cu and B.Cu. One GNDD
  stitch is moved clear of CAN2. The parallel 0.2mm signal traces use 0.5mm
  centre spacing (0.3mm edge gap) locally so no thin ground sliver fills the
  gap. The external ground corridor is retained on both copper layers.
  LED_PWM_OUT1 changes layers closer to J8, shortening its front-side run.
  Its rear-side diagonal follows CAN3_L with 0.5mm centre spacing (0.3mm
  copper gap), removing the thin ground finger between the long parallel
  runs. CAN3 H/L routing is unchanged by this PWM-only adjustment. Corners
  remain rounded. The user's latest shorter 5VP path beside J9 and removal
  of local ground stitches are preserved.
  Component positions and ground separation remain unchanged.
  Orin fixing holes, the 40-pin header and J5 have not moved. H1-H3 copper
  keepouts extend to the nearby edges; all distinct ground nets stay separate.
  Separate ORing BEFORE mounting the HAT on Orin. Trim residual tab stubs;
  recheck fan/cable clearances with the changed opening before assembly.
  Panel pricing, tab strength, support rails and assembly handling require
  fabricator review even though the outline is below 100 x 100mm.
  JLCPCB lists 1.6mm or 2mm mouse-bite panel board spacing:
  https://jlcpcb.com/capabilities/Capab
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
  1. R9/R12/R13/R14: 120ohm, 0805, 125mW. At 3V differential each dissipates
     75mW; at 3.3V, 90.75mW. Confirm bus voltage, duty cycle and temperature
     derating. The size increase improves margin but is not a 250mW rating
     or a fault-survival qualification. Fit termination only at bus ends.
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

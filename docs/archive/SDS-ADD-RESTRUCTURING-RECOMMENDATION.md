# SDS-ADD Restructuring Recommendation

**Date:** 2025-11-16
**Status:** Proposal
**Applies to:** SDS-ADD/1.0

---

## Issue

SDS-ADD is labeled as a "Unified Addendum" but its content overlaps significantly with primary specifications:

- **Section 4 (Precision Semantics)** defines INT/FP domains - could belong in SDS-QNT
- **Section 5 (Binary & Ternary)** defines quantization for specific bit-widths - also SDS-QNT material
- **Section 6 (Model Format)** defines serialization - architectural concern for SDS-ARCH
- **Section 7 (Runtime Execution)** defines inference behavior - architectural/runtime concern
- **Section 8 (Error Propagation)** defines error bounds - partly SDS-CAL, partly SDS-QNT

The document reads more like a **primary specification** than a supplementary addendum.

---

## Recommendation: Three Options

### **Option 1: Rename to SDS-IMPL (Implementation Specification)**

**Rationale:** This document defines implementation-level details that cross-cut other specs.

**Change:**
- Rename: `SDS-ADD` → `SDS-IMPL`
- Update title: "Implementation Details & Cross-Cutting Specifications"
- Update category: "Standards Track / Implementation"
- Clarify in scope: "This document consolidates implementation requirements that span multiple SDS specifications"

**Pros:**
- Honest about its role as a primary spec
- Still captures cross-cutting concerns
- More discoverable for implementers

**Cons:**
- Requires updating all cross-references
- May need to adjust dependency graph

---

### **Option 2: Restructure as True Addendum**

**Rationale:** Refactor to contain ONLY supplementary details not suitable for other specs.

**Changes:**

#### **Move to Other Specs:**
- **Section 4 (Precision Semantics)** → Merge into SDS-QNT (expand Section 3 on bit-width domains)
- **Section 5 (Binary & Ternary)** → Merge into SDS-QNT (new section on ultralow-bit quantization)
- **Section 6 (Model Format)** → Merge into SDS-ARCH (expand export architecture)
- **Section 7 (Runtime Execution)** → Merge into SDS-ARCH (expand runtime section)

#### **Keep in SDS-ADD:**
- **Section 3.1 (Notation Standards)** - stays (meta-specification concern)
- **Section 8 (Error Propagation)** - stays (global cross-layer error analysis)
- **Section 10 (Security Considerations)** - stays (cross-cutting)
- **New Section:** Implementation notes, compatibility matrices, version migration guides

**Pros:**
- Clean separation of primary vs. supplementary content
- Reduces redundancy
- True to "addendum" naming

**Cons:**
- Significant restructuring effort
- May fragment related content
- Other specs become larger

---

### **Option 3: Keep Structure, Improve Cross-References**

**Rationale:** Accept that SDS-ADD is a "catch-all" spec and make that explicit.

**Changes:**
- Update Section 2 (Purpose) to clearly state:
  > "SDS-ADD consolidates specifications that cross-cut multiple primary documents or do not fit cleanly into a single domain. While labeled an addendum, it contains normative requirements."

- Add explicit cross-references at the start of each section:
  - Section 4: "This section extends SDS-QNT with precision domain definitions"
  - Section 5: "This section extends SDS-QNT with ultralow-bit quantization details"
  - Section 6: "This section extends SDS-ARCH with model serialization requirements"
  - Section 7: "This section extends SDS-ARCH with runtime execution semantics"
  - Section 8: "This section integrates error bounds from SDS-QNT, SDS-ATTN, and SDS-CAL"

- Add dependency diagram showing how SDS-ADD relates to other specs

**Pros:**
- Minimal disruption
- Keeps related content together
- Quick to implement

**Cons:**
- Doesn't resolve naming confusion
- May still confuse readers expecting a true addendum

---

## Recommended Approach

**Adopt Option 3 initially**, then migrate to **Option 1** in a future version.

### **Immediate (Next Commit):**
1. Update Section 2 (Purpose) to clarify SDS-ADD's role as a consolidating specification
2. Add cross-reference notes at the start of each major section
3. Add a dependency/integration diagram in Section 9

### **Future Revision (SDS-ADD/2.0):**
1. Rename to SDS-IMPL
2. Possibly split out some content to other specs if they become too large

---

## Proposed Section 2 Revision

**Current:**
> SDS-ADD defines: Precision domains (INT, FP, ternary), Rounding & saturation rules...

**Proposed:**
> SDS-ADD consolidates cross-cutting implementation specifications that span multiple primary SDS documents. While labeled an "addendum," it contains normative requirements essential for complete implementation. It serves as:
>
> - A **precision reference** extending SDS-QNT with detailed domain specifications
> - A **runtime specification** extending SDS-ARCH with execution semantics
> - An **error analysis framework** integrating bounds from SDS-QNT, SDS-ATTN, and SDS-CAL
> - A **serialization standard** defining portable model formats
>
> This document does NOT override normative rules in other SDS specifications; it provides necessary implementation detail and integration guidance where ambiguity would otherwise exist.

---

## Impact Assessment

**Low Risk Changes (Option 3):**
- Update Purpose section: ~30 minutes
- Add cross-references: ~1 hour
- Add integration notes: ~2 hours
- **Total effort: ~3 hours**

**High Risk Changes (Option 1):**
- Rename and update all references: ~4 hours
- Update GUIDE and dependency docs: ~2 hours
- Validate no broken links: ~1 hour
- **Total effort: ~7 hours**

**Highest Risk (Option 2):**
- Content migration: ~12 hours
- Cross-reference validation: ~4 hours
- Ensure no content loss: ~2 hours
- **Total effort: ~18 hours**

---

## Conclusion

Recommend **Option 3** as immediate action, documenting intent to adopt **Option 1** in next major revision.

This provides:
- ✅ Immediate clarity without disruption
- ✅ Preserves existing structure
- ✅ Sets clear path for future improvement
- ✅ Minimal implementation risk

---

**Next Actions:**
1. Review and approve this recommendation
2. Implement Section 2 revision
3. Add cross-reference notes to sections 4-8
4. Schedule Option 1 migration for SDS-ADD/2.0

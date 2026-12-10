package org.odpreuse.owlapimetrics;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.TreeMap;
import java.util.stream.Collectors;

import org.semanticweb.owlapi.model.OWLAxiom;
import org.semanticweb.owlapi.model.OWLDocumentFormat;
import org.semanticweb.owlapi.model.OWLOntology;
import org.semanticweb.owlapi.profiles.OWL2DLProfile;
import org.semanticweb.owlapi.profiles.OWL2ELProfile;
import org.semanticweb.owlapi.profiles.OWL2QLProfile;
import org.semanticweb.owlapi.profiles.OWL2RLProfile;
import org.semanticweb.owlapi.profiles.OWLProfile;
import org.semanticweb.owlapi.profiles.OWLProfileViolation;
import org.semanticweb.owlapi.util.Construct;
import org.semanticweb.owlapi.util.DLExpressivityChecker;
import org.semanticweb.owlapi.util.Languages;

/**
 * The measurements of one ontology file. Column definitions:
 *
 * <dl>
 * <dt>path, status, error</dt>
 * <dd>the input path as given; ok | error | timeout | oom | skipped_size
 * (crashed is added by the Python driver); the failure message, flattened, with
 * local paths replaced by the path as given ({@link Main#relativise}).</dd>
 * <dt>format, load_ms, size_bytes</dt>
 * <dd>document format the OWL API recognised; load time; file size.</dd>
 * <dt>dl_name</dt>
 * <dd>{@code DLExpressivityChecker.getDescriptionLogicName()} verbatim. In OWL
 * API 5.5.1 this concatenates construct tokens (e.g. RRESTRCUCINTUNIVRESTRERIQ(D))
 * rather than naming a logic.</dd>
 * <dt>dl_languages</dt>
 * <dd>{@code expressibleInLanguages()}: the minimal named DLs (e.g. ALCHIQD,
 * SROIQD) able to express every construct found; several may be minimal.</dd>
 * <dt>constructs</dt>
 * <dd>the checker's constructs ({@link Construct} names) BEFORE it trims
 * subsumed ones, so F stays visible next to N or Q, H and + next to R,
 * LIMITED_EXISTENTIAL next to FULL_EXISTENTIAL. This is the set RQ3 compares
 * (the Python side applies the subsumption itself).</dd>
 * <dt>constructs_trimmed</dt>
 * <dd>{@code getConstructs()}, the trimmed set the DL name is built from.</dd>
 * <dt>owl2_el, owl2_ql, owl2_rl, owl2_dl</dt>
 * <dd>STRICT OWL 2 profile membership of the file alone, as loaded (imports
 * are never loaded).</dd>
 * <dt>owl2_*_ignoring_undeclared</dt>
 * <dd>the same, ignoring UseOfUndeclared* violations only.</dd>
 * <dt>owl2_*_ignoring_decl_iri</dt>
 * <dd>THE PRIMARY COLUMNS: membership ignoring declaration and IRI-syntax
 * violations, i.e. UseOfUndeclared* and UseOfNonAbsoluteIRI, with the axioms
 * that name a relative IRI left out (see n_relative_iri_axioms). Neither
 * changes which constructs a file uses: a file measured without its imports
 * uses entities declared elsewhere, and a relative IRI is a syntax defect.</dd>
 * <dt>n_relative_iri_axioms</dt>
 * <dd>axioms whose signature names an IRI that is not absolute. In this corpus
 * they are the ClassAssertion axioms the OWL API makes of the two empty
 * {@code <script xmlns=""/>} elements at the end of 68 Paper &amp; Repository
 * files (saved from a web page): class "script", an anonymous individual. They
 * are counted here and left out of constructs, constructs_trimmed, dl_name,
 * dl_languages and the *_ignoring_decl_iri columns, so the artefact cannot
 * change a construct or primary profile result (it adds UseOfAnonymousIndividual
 * in EL and QL, which no violation-type filter alone would catch). The strict
 * and *_ignoring_undeclared columns and the counts keep them.</dd>
 * <dt>dl_violation_types</dt>
 * <dd>strict OWL 2 DL violation classes with counts, most frequent first (top 8).</dd>
 * <dt>n_axioms, n_logical_axioms</dt>
 * <dd>all axioms; logical axioms (no declarations or annotation axioms); of the
 * file as loaded.</dd>
 * <dt>n_classes, n_object_properties, n_data_properties, n_individuals</dt>
 * <dd>entities in the file's signature (used or declared; imports excluded).</dd>
 * <dt>n_imports_declared</dt>
 * <dd>owl:imports directives (recorded, never followed).</dd>
 * <dt>xmx, timeout_s</dt>
 * <dd>the JVM's -Xmx and the per-file timeout the row was measured under
 * (filled by {@link Main}, failures included).</dd>
 * <dt>annotations_loaded</dt>
 * <dd>false when the file was loaded without its annotation axioms (Main
 * --no-annotations, the flagged retry of a giant that failed): constructs come
 * from logical axioms and do not change; counts and profiles can.</dd>
 * <dt>owlapi_version, tool_version</dt>
 * <dd>the OWL API release and the owlapi-metrics version that produced the row.</dd>
 * </dl>
 */
public final class Metrics {

    public static final List<String> COLUMNS = Collections.unmodifiableList(Arrays.asList(
        "path", "status", "error", "format", "load_ms", "size_bytes",
        "dl_name", "dl_languages", "constructs", "constructs_trimmed",
        "owl2_el", "owl2_ql", "owl2_rl", "owl2_dl",
        "owl2_el_ignoring_undeclared", "owl2_ql_ignoring_undeclared",
        "owl2_rl_ignoring_undeclared", "owl2_dl_ignoring_undeclared",
        "owl2_el_ignoring_decl_iri", "owl2_ql_ignoring_decl_iri",
        "owl2_rl_ignoring_decl_iri", "owl2_dl_ignoring_decl_iri",
        "n_relative_iri_axioms", "dl_violation_types",
        "n_axioms", "n_logical_axioms", "n_classes", "n_object_properties",
        "n_data_properties", "n_individuals", "n_imports_declared",
        "xmx", "timeout_s", "annotations_loaded", "owlapi_version", "tool_version"));

    public static final String OWLAPI_VERSION = buildProperty("owlapi.version");
    public static final String TOOL_VERSION = buildProperty("tool.version");

    private static final Map<String, OWLProfile> PROFILES = new LinkedHashMap<>();
    static {
        PROFILES.put("owl2_el", new OWL2ELProfile());
        PROFILES.put("owl2_ql", new OWL2QLProfile());
        PROFILES.put("owl2_rl", new OWL2RLProfile());
        PROFILES.put("owl2_dl", new OWL2DLProfile());
    }

    private Metrics() {}

    /** Load {@code f} offline with its annotation axioms and measure it. */
    public static Map<String, String> ofFile(File f) {
        return ofFile(f, true);
    }

    /** Load {@code f} offline and measure it. Ordinary failures give status=error. */
    public static Map<String, String> ofFile(File f, boolean loadAnnotations) {
        long t0 = System.nanoTime();
        OWLOntology o;
        try {
            o = OfflineLoader.load(f, loadAnnotations);
        } catch (Exception | StackOverflowError e) {
            Map<String, String> r = failure(f, "error",
                e.getClass().getSimpleName() + ": " + e.getMessage());
            r.put("annotations_loaded", Boolean.toString(loadAnnotations));
            return r;
        }
        long loadMs = (System.nanoTime() - t0) / 1_000_000;
        try {
            Map<String, String> r = measure(o);
            r.put("path", f.getPath());
            r.put("load_ms", Long.toString(loadMs));
            r.put("size_bytes", Long.toString(f.length()));
            r.put("annotations_loaded", Boolean.toString(loadAnnotations));
            return r;
        } catch (Exception | StackOverflowError e) {
            Map<String, String> r = failure(f, "error", "measure: "
                + e.getClass().getSimpleName() + ": " + e.getMessage());
            r.put("annotations_loaded", Boolean.toString(loadAnnotations));
            return r;
        }
    }

    /** A row for a file that could not be measured. */
    public static Map<String, String> failure(File f, String status, String error) {
        Map<String, String> r = empty();
        r.put("path", f.getPath());
        r.put("status", status);
        r.put("error", flatten(error, 300));
        r.put("size_bytes", Long.toString(f.length()));
        r.put("owlapi_version", OWLAPI_VERSION);
        r.put("tool_version", TOOL_VERSION);
        return r;
    }

    static Map<String, String> measure(OWLOntology o) throws ReflectiveOperationException {
        Map<String, String> r = empty();
        r.put("status", "ok");
        OWLDocumentFormat fmt = o.getOWLOntologyManager().getOntologyFormat(o);
        r.put("format", fmt == null ? "" : fmt.getKey());

        // 1. the file as loaded: counts, strict profiles, ignoring undeclared only
        r.put("n_axioms", Integer.toString(o.getAxiomCount()));
        r.put("n_logical_axioms", Integer.toString(o.getLogicalAxiomCount()));
        r.put("n_classes", Long.toString(o.classesInSignature().count()));
        r.put("n_object_properties", Long.toString(o.objectPropertiesInSignature().count()));
        r.put("n_data_properties", Long.toString(o.dataPropertiesInSignature().count()));
        r.put("n_individuals", Long.toString(o.individualsInSignature().count()));
        r.put("n_imports_declared", Long.toString(o.importsDeclarations().count()));
        Map<String, List<OWLProfileViolation>> asLoaded = violations(o);
        for (Map.Entry<String, List<OWLProfileViolation>> e : asLoaded.entrySet()) {
            r.put(e.getKey(), Boolean.toString(e.getValue().isEmpty()));
            r.put(e.getKey() + "_ignoring_undeclared",
                Boolean.toString(e.getValue().stream().allMatch(Metrics::isUndeclared)));
        }
        r.put("dl_violation_types", violationTypes(asLoaded.get("owl2_dl")));

        // 2. without the axioms that name a relative IRI (the <script/> artefact)
        List<OWLAxiom> relative = o.axioms().filter(Metrics::hasRelativeIri)
            .collect(Collectors.toList());
        r.put("n_relative_iri_axioms", Integer.toString(relative.size()));
        Map<String, List<OWLProfileViolation>> primary = asLoaded;
        if (!relative.isEmpty()) {
            o.getOWLOntologyManager().removeAxioms(o, relative.stream());
            primary = violations(o);
        }
        for (Map.Entry<String, List<OWLProfileViolation>> e : primary.entrySet()) {
            r.put(e.getKey() + "_ignoring_decl_iri",
                Boolean.toString(e.getValue().stream().allMatch(Metrics::isIgnoredInPrimary)));
        }

        DLExpressivityChecker chk = new DLExpressivityChecker(Collections.singleton(o));
        Set<Construct> raw = untrimmedConstructs(chk, o);
        r.put("dl_name", chk.getDescriptionLogicName());
        r.put("dl_languages", chk.expressibleInLanguages().stream().map(Languages::toString)
            .collect(Collectors.joining("|")));
        r.put("constructs", names(raw));
        r.put("constructs_trimmed", names(chk.getConstructs()));
        r.put("owlapi_version", OWLAPI_VERSION);
        r.put("tool_version", TOOL_VERSION);
        return r;
    }

    private static Map<String, List<OWLProfileViolation>> violations(OWLOntology o) {
        Map<String, List<OWLProfileViolation>> out = new LinkedHashMap<>();
        for (Map.Entry<String, OWLProfile> e : PROFILES.entrySet()) {
            out.put(e.getKey(), new ArrayList<>(e.getValue().checkOntology(o).getViolations()));
        }
        return out;
    }

    /**
     * The checker's constructs before trimming. The checker visits the logical
     * axioms once, adds constructs to a private set, then removes the subsumed
     * ones in place when asked for its constructs or name. Visiting the axioms
     * here fills the set without trimming it, and a copy is taken before the
     * name is requested. Pinned to OWL API 5.5.1 (MetricsTest checks it).
     */
    @SuppressWarnings("unchecked")
    static Set<Construct> untrimmedConstructs(DLExpressivityChecker chk, OWLOntology o)
        throws ReflectiveOperationException {
        o.logicalAxioms().forEach(ax -> ax.accept(chk));
        Field f = DLExpressivityChecker.class.getDeclaredField("constructs");
        f.setAccessible(true);
        Set<Construct> found = (Set<Construct>) f.get(chk);
        Set<Construct> copy = EnumSet.noneOf(Construct.class);
        if (found != null) {
            copy.addAll(found);
        }
        return copy;
    }

    static boolean isUndeclared(OWLProfileViolation v) {
        return v.getClass().getSimpleName().startsWith("UseOfUndeclared");
    }

    /** UseOfUndeclared* or UseOfNonAbsoluteIRI, or raised by a relative-IRI axiom. */
    static boolean isIgnoredInPrimary(OWLProfileViolation v) {
        if (isUndeclared(v) || v.getClass().getSimpleName().equals("UseOfNonAbsoluteIRI")) {
            return true;
        }
        OWLAxiom ax = v.getAxiom();
        return ax != null && hasRelativeIri(ax);
    }

    static boolean hasRelativeIri(OWLAxiom ax) {
        return ax.signature().anyMatch(e -> !e.getIRI().isAbsolute());
    }

    static String violationTypes(List<OWLProfileViolation> v) {
        Map<String, Integer> n = new TreeMap<>();
        for (OWLProfileViolation x : v) {
            n.merge(x.getClass().getSimpleName(), 1, Integer::sum);
        }
        return n.entrySet().stream()
            .sorted((a, b) -> b.getValue().equals(a.getValue()) ? a.getKey().compareTo(b.getKey())
                : b.getValue() - a.getValue())
            .limit(8).map(e -> e.getKey() + ":" + e.getValue())
            .collect(Collectors.joining("|"));
    }

    static String names(Collection<Construct> cs) {
        EnumSet<Construct> sorted = EnumSet.noneOf(Construct.class);
        sorted.addAll(cs);
        return sorted.stream().map(Construct::name).collect(Collectors.joining("|"));
    }

    static Map<String, String> empty() {
        Map<String, String> r = new LinkedHashMap<>();
        for (String c : COLUMNS) {
            r.put(c, "");
        }
        return r;
    }

    static String flatten(String s, int max) {
        if (s == null) {
            return "";
        }
        String t = s.replaceAll("\\s+", " ").trim();
        return t.length() > max ? t.substring(0, max) : t;
    }

    private static String buildProperty(String key) {
        Properties p = new Properties();
        try (InputStream in = Metrics.class.getResourceAsStream("/owlapi-metrics.properties")) {
            if (in != null) {
                p.load(in);
            }
        } catch (IOException e) {
            return "";
        }
        return p.getProperty(key, "");
    }
}

package org.odpreuse.owlapimetrics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * One file in, one row of measurements out. Each test names the defect of the
 * v1.x rdflib labeller (rq_stats.dl_label) that the measurement must not repeat.
 */
class MetricsTest {

    static final String TTL = "@prefix : <http://ex.org/o#> .\n"
        + "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        + "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        + "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        + "<http://ex.org/o> a owl:Ontology .\n";

    @TempDir
    Path dir;

    File file(String name, String text) throws IOException {
        Path p = dir.resolve(name);
        Files.write(p, text.getBytes(StandardCharsets.UTF_8));
        return p.toFile();
    }

    static Set<String> set(String pipeJoined) {
        return pipeJoined.isEmpty() ? new HashSet<>()
            : new HashSet<>(Arrays.asList(pipeJoined.split("\\|")));
    }

    @Test
    void functionalPropertyStaysVisibleBesideQualifiedCardinality() throws IOException {
        // OWL API trims F when Q is present; RQ3 keeps the two groups apart, so
        // the untrimmed set must still show the functional property.
        Map<String, String> r = Metrics.ofFile(file("fq.ttl", TTL
            + ":p a owl:ObjectProperty, owl:FunctionalProperty .\n"
            + ":A a owl:Class ; rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :p ;\n"
            + "   owl:minQualifiedCardinality \"2\"^^xsd:nonNegativeInteger ; owl:onClass :B ] .\n"
            + ":B a owl:Class .\n"));

        assertEquals("ok", r.get("status"), r.get("error"));
        assertTrue(set(r.get("constructs")).containsAll(Set.of("F", "Q")), r.get("constructs"));
        assertTrue(set(r.get("constructs_trimmed")).contains("Q"));
        assertFalse(set(r.get("constructs_trimmed")).contains("F"));
    }

    @Test
    void subPropertyOfIsARoleHierarchyAndTransitivityIsItsOwnConstruct() throws IOException {
        // dl_label added H for transitive/symmetric properties and ignored subPropertyOf.
        Map<String, String> r = Metrics.ofFile(file("h.ttl", TTL
            + ":p a owl:ObjectProperty ; rdfs:subPropertyOf :q .\n"
            + ":q a owl:ObjectProperty, owl:TransitiveProperty .\n"));

        Set<String> c = set(r.get("constructs"));
        assertTrue(c.contains("ROLE_HIERARCHY"), r.get("constructs"));
        assertTrue(c.contains("ROLE_TRANSITIVE"), r.get("constructs"));
    }

    @Test
    void cardinalityWithALiteralValueIsDetectedInRdfXml() throws IOException {
        // dl_label never saw cardinality: stripping removed every literal first.
        String rdf = "<?xml version=\"1.0\"?>\n"
            + "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"\n"
            + "  xmlns:rdfs=\"http://www.w3.org/2000/01/rdf-schema#\"\n"
            + "  xmlns:owl=\"http://www.w3.org/2002/07/owl#\">\n"
            + " <owl:Ontology rdf:about=\"http://ex.org/c\"/>\n"
            + " <owl:ObjectProperty rdf:about=\"http://ex.org/c#p\"/>\n"
            + " <owl:Class rdf:about=\"http://ex.org/c#A\">\n"
            + "  <rdfs:subClassOf><owl:Restriction>\n"
            + "   <owl:onProperty rdf:resource=\"http://ex.org/c#p\"/>\n"
            + "   <owl:minCardinality rdf:datatype=\"http://www.w3.org/2001/XMLSchema#nonNegativeInteger\">1</owl:minCardinality>\n"
            + "  </owl:Restriction></rdfs:subClassOf>\n"
            + " </owl:Class>\n"
            + "</rdf:RDF>\n";
        Map<String, String> r = Metrics.ofFile(file("card.owl", rdf));

        assertEquals("ok", r.get("status"), r.get("error"));
        assertTrue(set(r.get("constructs")).contains("N"), r.get("constructs"));
    }

    @Test
    void universalRestrictionIsOutsideOwl2El() throws IOException {
        // dl_label called an ontology with only some/allValuesFrom "EL".
        Map<String, String> r = Metrics.ofFile(file("all.ttl", TTL
            + ":p a owl:ObjectProperty .\n:A a owl:Class .\n:B a owl:Class .\n"
            + ":A rdfs:subClassOf [ a owl:Restriction ; owl:onProperty :p ; owl:allValuesFrom :B ] .\n"));

        assertTrue(set(r.get("constructs")).contains("UNIVERSAL_RESTRICTION"));
        assertEquals("false", r.get("owl2_el"));
        assertEquals("true", r.get("owl2_dl"));
    }

    @Test
    void undeclaredEntitiesFailOwl2DlOnlyInTheStrictVariant() throws IOException {
        // A single file without its imports uses entities declared elsewhere.
        Map<String, String> r = Metrics.ofFile(file("undecl.ttl", TTL
            + ":A a owl:Class ; rdfs:subClassOf :B .\n"));

        assertEquals("false", r.get("owl2_dl"));
        assertEquals("true", r.get("owl2_dl_ignoring_undeclared"));
        assertEquals("true", r.get("owl2_dl_ignoring_decl_iri"));
        assertTrue(r.get("dl_violation_types").contains("UseOfUndeclaredClass"),
            r.get("dl_violation_types"));
    }

    static final String RDF_HEAD = "<?xml version=\"1.0\"?>\n"
        + "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"\n"
        + "  xmlns:rdfs=\"http://www.w3.org/2000/01/rdf-schema#\"\n"
        + "  xmlns:owl=\"http://www.w3.org/2002/07/owl#\">\n"
        + " <owl:Ontology rdf:about=\"http://ex.org/s\"/>\n"
        + " <owl:ObjectProperty rdf:about=\"http://ex.org/s#p\"/>\n"
        + " <owl:Class rdf:about=\"http://ex.org/s#B\"/>\n"
        + " <owl:Class rdf:about=\"http://ex.org/s#A\">\n"
        + "  <rdfs:subClassOf><owl:Restriction>\n"
        + "   <owl:onProperty rdf:resource=\"http://ex.org/s#p\"/>\n"
        + "   <owl:someValuesFrom rdf:resource=\"http://ex.org/s#B\"/>\n"
        + "  </owl:Restriction></rdfs:subClassOf>\n"
        + " </owl:Class>\n";

    @Test
    void theScriptArtefactChangesNoConstructAndNoPrimaryProfile() throws IOException {
        // 68 Paper & Repository files end with two <script xmlns=""/> elements
        // (saved from a web page). The OWL API reads each as a ClassAssertion of
        // the relative IRI "script" on an anonymous individual: UseOfUndeclaredClass
        // and UseOfNonAbsoluteIRI everywhere, and UseOfAnonymousIndividual in EL
        // and QL. The primary columns must not see it; strict ones still do.
        Map<String, String> base = Metrics.ofFile(file("base.owl", RDF_HEAD + "</rdf:RDF>\n"));
        Map<String, String> art = Metrics.ofFile(file("artefact.owl", RDF_HEAD
            + "<script xmlns=\"\"/><script xmlns=\"\"/></rdf:RDF>\n"));

        assertEquals("ok", art.get("status"), art.get("error"));
        assertEquals("0", base.get("n_relative_iri_axioms"));
        assertEquals("2", art.get("n_relative_iri_axioms"));
        assertEquals(base.get("constructs"), art.get("constructs"));
        assertEquals(base.get("dl_languages"), art.get("dl_languages"));
        for (String p : new String[] {"owl2_el", "owl2_ql", "owl2_rl", "owl2_dl"}) {
            assertEquals(base.get(p + "_ignoring_decl_iri"), art.get(p + "_ignoring_decl_iri"), p);
        }
        assertEquals("true", base.get("owl2_el_ignoring_decl_iri"));
        assertEquals("true", base.get("owl2_dl"));
        assertEquals("false", art.get("owl2_dl"));
        assertEquals("false", art.get("owl2_el_ignoring_undeclared"));
    }

    @Test
    void annotationAxiomsCanBeLeftOutAndTheRowSaysSo() throws IOException {
        File f = file("ann.ttl", TTL
            + ":A a owl:Class ; rdfs:label \"A\" ; rdfs:comment \"an A\" ; rdfs:subClassOf :B .\n"
            + ":B a owl:Class .\n");
        Map<String, String> with = Metrics.ofFile(f);
        Map<String, String> without = Metrics.ofFile(f, false);

        assertEquals("true", with.get("annotations_loaded"));
        assertEquals("false", without.get("annotations_loaded"));
        assertEquals("ok", without.get("status"), without.get("error"));
        assertEquals(Integer.parseInt(with.get("n_axioms")) - 2,
            Integer.parseInt(without.get("n_axioms")));
        assertEquals(with.get("constructs"), without.get("constructs"));
        assertEquals(with.get("n_logical_axioms"), without.get("n_logical_axioms"));
    }

    @Test
    void countsAndTheCheckersLanguageNames() throws IOException {
        Map<String, String> r = Metrics.ofFile(file("small.ttl", TTL
            + ":A a owl:Class . :B a owl:Class . :p a owl:ObjectProperty .\n"
            + ":A rdfs:subClassOf :B .\n"));

        assertEquals("1", r.get("n_logical_axioms"));
        assertEquals("2", r.get("n_classes"));
        assertEquals("1", r.get("n_object_properties"));
        assertEquals("0", r.get("n_data_properties"));
        assertFalse(r.get("dl_languages").isEmpty());
        assertEquals("5.5.1", r.get("owlapi_version"));
    }

    @Test
    void importsAreNeverFetched() throws IOException {
        // A local server that would serve the imported pattern and counts requests.
        AtomicInteger requests = new AtomicInteger();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", ex -> {
            requests.incrementAndGet();
            byte[] body = (TTL + ":Imported a owl:Class .\n").getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(200, body.length);
            ex.getResponseBody().write(body);
            ex.close();
        });
        server.start();
        try {
            String iri = "http://127.0.0.1:" + server.getAddress().getPort() + "/pattern.owl";
            Map<String, String> r = Metrics.ofFile(file("imp.ttl", TTL
                + "<http://ex.org/o> owl:imports <" + iri + "> .\n:A a owl:Class .\n"));

            assertEquals("ok", r.get("status"), r.get("error"));
            assertEquals("1", r.get("n_imports_declared"));
            assertEquals("1", r.get("n_classes"));
            assertEquals(0, requests.get(), "the import was fetched");
        } finally {
            server.stop(0);
        }
    }

    @Test
    void externalEntitiesAreNotExpanded() throws IOException {
        File leak = file("leak.xml", "<owl:Class xmlns:owl=\"http://www.w3.org/2002/07/owl#\""
            + " xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\""
            + " rdf:about=\"http://ex.org/x#Leaked\"/>");
        String rdf = "<?xml version=\"1.0\"?>\n"
            + "<!DOCTYPE rdf:RDF [<!ENTITY leak SYSTEM \"" + leak.toURI() + "\">]>\n"
            + "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"\n"
            + "  xmlns:owl=\"http://www.w3.org/2002/07/owl#\">\n"
            + " <owl:Ontology rdf:about=\"http://ex.org/x\"/>\n"
            + " <owl:Class rdf:about=\"http://ex.org/x#Own\"/>\n"
            + " &leak;\n"
            + "</rdf:RDF>\n";
        Map<String, String> r = Metrics.ofFile(file("xxe.owl", rdf));

        // either the reference is refused (error) or skipped; never read
        assertFalse("ok".equals(r.get("status")) && !"1".equals(r.get("n_classes")),
            r.toString());
    }

    @Test
    void anUnreadableFileIsAnErrorRowNotAnException() throws IOException {
        Map<String, String> r = Metrics.ofFile(file("bad.owl", "this is not RDF {"));

        assertEquals("error", r.get("status"));
        assertFalse(r.get("error").isEmpty());
        assertEquals(Metrics.COLUMNS.size(), r.size());
    }
}

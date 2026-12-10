package org.odpreuse.owlapimetrics;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;

import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.io.StreamDocumentSource;
import org.semanticweb.owlapi.model.IRI;
import org.semanticweb.owlapi.model.MissingImportHandlingStrategy;
import org.semanticweb.owlapi.model.OWLOntology;
import org.semanticweb.owlapi.model.OWLOntologyCreationException;
import org.semanticweb.owlapi.model.OWLOntologyLoaderConfiguration;
import org.semanticweb.owlapi.model.OWLOntologyManager;

/**
 * Loads exactly one file, the way the rdflib pipeline sees it: imports are
 * never followed and nothing is fetched from the network.
 *
 * <ul>
 * <li>Every import IRI is mapped to a local path that does not exist, and
 * missing imports are ignored silently, so an {@code owl:imports} is recorded
 * (n_imports_declared) but never loaded or dereferenced.</li>
 * <li>The JSON-LD parser is banned: it can dereference remote {@code @context}
 * documents. No gated file is JSON-LD.</li>
 * <li>External XML entities and DTDs are not read: the OWL API's SAX factory
 * disables them, and {@link Main} also denies every protocol through the JAXP
 * {@code javax.xml.accessExternalDTD} / {@code accessExternalSchema}
 * properties.</li>
 * </ul>
 * A fresh manager per file keeps files independent and lets the heap be
 * reclaimed between them.
 */
public final class OfflineLoader {

    static final IRI NOWHERE = IRI.create(new File(
        System.getProperty("java.io.tmpdir"), "owlapi-metrics-no-import/none.owl"));

    static final String BANNED_PARSERS = "org.semanticweb.owlapi.rio.RioJsonLDParserFactory";

    private OfflineLoader() {}

    public static OWLOntology load(File file) throws OWLOntologyCreationException {
        return load(file, true);
    }

    /**
     * As {@link #load(File)}; with {@code loadAnnotations} false the annotation
     * axioms are not loaded (the flagged fallback for a giant that failed).
     */
    public static OWLOntology load(File file, boolean loadAnnotations)
        throws OWLOntologyCreationException {
        OWLOntologyManager m = OWLManager.createOWLOntologyManager();
        m.getIRIMappers().clear();
        m.getIRIMappers().add(iri -> NOWHERE);
        OWLOntologyLoaderConfiguration cfg = m.getOntologyLoaderConfiguration()
            .setMissingImportHandlingStrategy(MissingImportHandlingStrategy.SILENT)
            .setFollowRedirects(false)
            .setReportStackTraces(false)
            .setLoadAnnotationAxioms(loadAnnotations)
            .setBannedParsers(BANNED_PARSERS);
        m.setOntologyLoaderConfiguration(cfg);
        // StreamDocumentSource copies the bytes into memory when it is built, so
        // the file is closed here whatever the parsers do. (A FileDocumentSource
        // is reopened by each parser tried, and a failing parser can leave its
        // handle open.) The document IRI stays the file's, so relative IRIs
        // resolve exactly as when the OWL API reads the file itself.
        StreamDocumentSource source;
        try (InputStream in = new BufferedInputStream(new FileInputStream(file))) {
            source = new StreamDocumentSource(in, IRI.create(file));
        } catch (IOException e) {
            throw new OWLOntologyCreationException("cannot read " + file + ": " + e.getMessage(), e);
        }
        return m.loadOntologyFromOntologyDocument(source, cfg);
    }
}

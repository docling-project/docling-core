## [v2.110.0](https://github.com/docling-project/docling-core/releases/tag/v2.110.0) - 2026-12-07

### Feature

* Adopt DocLang 0.11 tracks with optional times and rich turns ([#1125](https://github.com/docling-project/docling-core/issues/1125)) ([`120f333`](https://github.com/docling-project/docling-core/commit/120f3330a4c16f7926bce3969c21ee4dd1ffcfe0))

### Fix

* **doclang:** Keep header flags on rich table cells when deserializing DocLang ([#1116](https://github.com/docling-project/docling-core/issues/1116)) ([`24ee022`](https://github.com/docling-project/docling-core/commit/24ee022b98953d2b5fe2a2306a9e16c2e5941b89))

## [v2.109.0](https://github.com/docling-project/docling-core/releases/tag/v2.109.0) - 2026-12-01

### Feature

* **chunker:** Load tokenizers from an artifacts path ([#1089](https://github.com/docling-project/docling-core/issues/1089)) ([`8bcdbca`](https://github.com/docling-project/docling-core/commit/8bcdbcaef6b481454652d9f20e8e48b2b66e0a2a))

### Fix

* **webvtt:** Keep cues with misnested end tags ([#1079](https://github.com/docling-project/docling-core/issues/1079)) ([`41d37fc`](https://github.com/docling-project/docling-core/commit/41d37fc5bcbb091909b432a02694b58dcd2ed52d))
* **doclang:** Keep empty headings when deserializing DocLang ([#1092](https://github.com/docling-project/docling-core/issues/1092)) ([`81b82c8`](https://github.com/docling-project/docling-core/commit/81b82c8d1c90c20d8e205206f81d2179607e739e))
* **chunker:** Import huggingface_hub only when it is needed ([#1040](https://github.com/docling-project/docling-core/issues/1040)) ([`c1dcb54`](https://github.com/docling-project/docling-core/commit/c1dcb5452a3286578ff6152d46124b1c1c483833))
* **chunker:** Leave room for special tokens in auto-detected `max_tokens` ([#1084](https://github.com/docling-project/docling-core/issues/1084)) ([`5a646d1`](https://github.com/docling-project/docling-core/commit/5a646d1bedf901b3dac30fae5c8473f63e32b05c))
* **azure:** Empty the accumulator at the start of each document pass ([#1044](https://github.com/docling-project/docling-core/issues/1044)) ([`fa6aa26`](https://github.com/docling-project/docling-core/commit/fa6aa267d2e997da7f489f6e526845aad9698120))
* **doclang:** Keep <rtl> on escaped text, captions and table cells ([#1087](https://github.com/docling-project/docling-core/issues/1087)) ([`3638cd7`](https://github.com/docling-project/docling-core/commit/3638cd78043fb0f55c9f899de57695bc23add283))
* **webvtt:** Follow the empty-line rule and skip the metadata header ([#1031](https://github.com/docling-project/docling-core/issues/1031)) ([`76afe17`](https://github.com/docling-project/docling-core/commit/76afe1715767ce3887aba8b82b4c21275bb046c6))
* **doclang:** Don't leak the page-break sentinel when add_page_break is off ([#884](https://github.com/docling-project/docling-core/issues/884)) ([`398b874`](https://github.com/docling-project/docling-core/commit/398b8744c7b0b36fa927dc100c62892f0d0b2adb))
* Name a DataFrame column once for a header cell that spans header rows ([#1050](https://github.com/docling-project/docling-core/issues/1050)) ([`30bb334`](https://github.com/docling-project/docling-core/commit/30bb334d759f7309a85fa93be75e07ad0673c8c4))
* **webvtt:** Keep the line break after a span start tag ([#1088](https://github.com/docling-project/docling-core/issues/1088)) ([`0599deb`](https://github.com/docling-project/docling-core/commit/0599debf8f13638c719cc372955511e1a4ae20cd))
* **webvtt:** Keep the line break after a span end tag ([#1029](https://github.com/docling-project/docling-core/issues/1029)) ([`5dabd82`](https://github.com/docling-project/docling-core/commit/5dabd82a15bf34f41b39f40e870623307579a222))
* Silence expected test warnings and avoid pandas dtype deprecation ([#1086](https://github.com/docling-project/docling-core/issues/1086)) ([`e2027e9`](https://github.com/docling-project/docling-core/commit/e2027e94a198a31a2490d4dc80e25dbb23838dbc))
* **markdown:** Indent the block children of a list item to its content column ([#830](https://github.com/docling-project/docling-core/issues/830)) ([`1d55d90`](https://github.com/docling-project/docling-core/commit/1d55d90bf237ed89bfef0d69e068016060a7ccd2))
* **doclang:** Load a DocLang archive without writing next to it ([#1080](https://github.com/docling-project/docling-core/issues/1080)) ([`ede3b17`](https://github.com/docling-project/docling-core/commit/ede3b176d4260dbd2fe4d72dec9b3316b2d62404))
* **doc:** Reject negative and inverted table cell offsets ([#887](https://github.com/docling-project/docling-core/issues/887)) ([`7ae50c5`](https://github.com/docling-project/docling-core/commit/7ae50c547d1566ebb7640c4c7924dae7455165dc))
* Preserve rich headings in exports and chunk metadata ([#933](https://github.com/docling-project/docling-core/issues/933)) ([`cb4c09d`](https://github.com/docling-project/docling-core/commit/cb4c09d6da33cfc2896b464421d79b44ff159be5))
* **html:** Render multi-line table cell text with <br> ([#1063](https://github.com/docling-project/docling-core/issues/1063)) ([`4fc7083`](https://github.com/docling-project/docling-core/commit/4fc7083c5d5813986cdfafee689f3d63c56ef367))
* **doc:** Make delete_items linear in the number of items ([#1072](https://github.com/docling-project/docling-core/issues/1072)) ([`625d05a`](https://github.com/docling-project/docling-core/commit/625d05a8c0d9f1c4136e5575e76cf03d46870d27))
* **dclq:** Align XML size handling with docling-core and ship py.typed ([#1071](https://github.com/docling-project/docling-core/issues/1071)) ([`e8bf2bb`](https://github.com/docling-project/docling-core/commit/e8bf2bb54403dc1410ddd71c95e7dfb7c9317482))
* **webvtt:** Sort cues by start time instead of rejecting the file ([#1066](https://github.com/docling-project/docling-core/issues/1066)) ([`68084d4`](https://github.com/docling-project/docling-core/commit/68084d4bf98806698b682787ba28d482d7ac5256))
* **html:** Stop key-value graph rendering at a to_child cycle ([#923](https://github.com/docling-project/docling-core/issues/923)) ([`0f9518a`](https://github.com/docling-project/docling-core/commit/0f9518a45a6f8568924221b3244fb0dfd5ec6b16))
* **serializer:** Preserve code language in Markdown and HTML ([#1039](https://github.com/docling-project/docling-core/issues/1039)) ([`16d749e`](https://github.com/docling-project/docling-core/commit/16d749ea3ba2d4aed3e32ccc5f70f72783cafc0d))
* **serializer:** Forward per-call parameter patches across serializers ([#1004](https://github.com/docling-project/docling-core/issues/1004)) ([`c86bec5`](https://github.com/docling-project/docling-core/commit/c86bec5b6a8107cdcf45f6e536a6edbdae7040f2))
* **markdown:** Hang a sub-list that no item precedes on an empty list item ([#883](https://github.com/docling-project/docling-core/issues/883)) ([`d8bcd60`](https://github.com/docling-project/docling-core/commit/d8bcd6081c072aeae6fae38d18d5daf0d561ad8d))
* **doclang:** Keep pages without content aligned with their page images ([#993](https://github.com/docling-project/docling-core/issues/993)) ([`f347b36`](https://github.com/docling-project/docling-core/commit/f347b36bb6203ebdeb9decad56dd2bf14c9e061f))

### Documentation

* Fix broken links to docling examples ([#1082](https://github.com/docling-project/docling-core/issues/1082)) ([`cd06e74`](https://github.com/docling-project/docling-core/commit/cd06e74a31eacb999b951d5170877695689fe0d1))

### Performance

* Avoid discarded empty cells when building table grids ([#1090](https://github.com/docling-project/docling-core/issues/1090)) ([`d04c764`](https://github.com/docling-project/docling-core/commit/d04c764bd6d0fd1417f4281462eca8246a8b8a63))

## [v2.108.0](https://github.com/docling-project/docling-core/releases/tag/v2.108.0) - 2026-11-20

### Feature

* Add TrackItem and DocLang `<track>` support ([#940](https://github.com/docling-project/docling-core/issues/940)) ([`6cb1101`](https://github.com/docling-project/docling-core/commit/6cb11010e58c97c65ef05ed90ccb0c68e761b20d))

## [v2.107.1](https://github.com/docling-project/docling-core/releases/tag/v2.107.1) - 2026-11-16

### Fix

* **webvtt:** Keep a sub-millisecond cue serializable ([#1014](https://github.com/docling-project/docling-core/issues/1014)) ([`3faf821`](https://github.com/docling-project/docling-core/commit/3faf82187053f646a5711f2ebae3be9f7bb1a0e0))
* **webvtt:** Escape cue text and voice names when exporting to WebVTT ([#972](https://github.com/docling-project/docling-core/issues/972)) ([`b11a140`](https://github.com/docling-project/docling-core/commit/b11a1400a2012f40db357d83342b3c183fa098a2))
* **webvtt:** Keep whitespace-only lines inside a cue ([#975](https://github.com/docling-project/docling-core/issues/975)) ([`eb54920`](https://github.com/docling-project/docling-core/commit/eb54920b13569d4cffa9ab4db4d002593c6b5176))
* **webvtt:** Parse cue ruby spans instead of dropping their cues ([#935](https://github.com/docling-project/docling-core/issues/935)) ([`18e6be7`](https://github.com/docling-project/docling-core/commit/18e6be77e005af3b3a66357b3c92d73a42e6ab84))
* **webvtt:** Resolve every HTML character reference in cue text ([#926](https://github.com/docling-project/docling-core/issues/926)) ([`876ca93`](https://github.com/docling-project/docling-core/commit/876ca93c703fc2fdf928be96b08b15dce0f1da2e))

## [v2.107.0](https://github.com/docling-project/docling-core/releases/tag/v2.107.0) - 2026-11-13

### Feature

* **document:** Get the smallest page size that contains all content of a page ([#1013](https://github.com/docling-project/docling-core/issues/1013)) ([`e437598`](https://github.com/docling-project/docling-core/commit/e437598891f2d8c997bc75a298dc9a63123b3e19))
* **ci:** Harden AI PR triage security and robustness ([#990](https://github.com/docling-project/docling-core/issues/990)) ([`fa12a43`](https://github.com/docling-project/docling-core/commit/fa12a43fa925e385f6e6d2607df3637e9aa1a3f8))
* Add opt-in HTML fallback for formatting in Markdown export ([#661](https://github.com/docling-project/docling-core/issues/661)) ([`626ff46`](https://github.com/docling-project/docling-core/commit/626ff46ae30a010f95fcd75060c83a16f0fc0735))

### Fix

* **doclang:** Preserve hyperlinks in round trip ([#1019](https://github.com/docling-project/docling-core/issues/1019)) ([`981489f`](https://github.com/docling-project/docling-core/commit/981489fb2d7fbad7f743bc0b7d7ba11cbdabd848))
* **markdown:** Preserve edge spaces in inline code spans ([#981](https://github.com/docling-project/docling-core/issues/981)) ([`d7e5459`](https://github.com/docling-project/docling-core/commit/d7e545952a2988e01baa25c90e53443001afa70c))
* **chunker:** Keep origin on heading-only chunks ([#999](https://github.com/docling-project/docling-core/issues/999)) ([`94c804b`](https://github.com/docling-project/docling-core/commit/94c804b95a036ddd21ebbee778c96b6899520569))
* **file:** Preserve semicolons in quoted remote filenames ([#944](https://github.com/docling-project/docling-core/issues/944)) ([`984112f`](https://github.com/docling-project/docling-core/commit/984112f7af017c81dc5de51ad6dbd8f143374a12))
* **serializer:** Preserve floating-item footnotes in LaTeX and DocTags ([#897](https://github.com/docling-project/docling-core/issues/897)) ([`186741a`](https://github.com/docling-project/docling-core/commit/186741a33935724dec0f9a21fd3ce917eaae5564))
* **doclang:** Don't rewrite the document's provenance when splitting a multi-prov item ([#832](https://github.com/docling-project/docling-core/issues/832)) ([`4b029a5`](https://github.com/docling-project/docling-core/commit/4b029a5f2b3ad8778e681bd30d45e33702da0008))
* **serializer:** Escape # in LaTeX inline code with a single backslash ([#950](https://github.com/docling-project/docling-core/issues/950)) ([`d25d97b`](https://github.com/docling-project/docling-core/commit/d25d97bff9cbdd577674abc561d0a731de268029))
* **latex:** Recognize nested groups in document titles ([#983](https://github.com/docling-project/docling-core/issues/983)) ([`3e3be95`](https://github.com/docling-project/docling-core/commit/3e3be95e9de7472e78da2068ae2b281e4dd34611))

## [v2.106.0](https://github.com/docling-project/docling-core/releases/tag/v2.106.0) - 2026-11-04

### Feature

* Make inline serializers concatenate runs faithfully ([#693](https://github.com/docling-project/docling-core/issues/693)) ([`738abee`](https://github.com/docling-project/docling-core/commit/738abeee008dc4607352c09c89bb0589ae4a1fc1))

### Fix

* **doclang:** Stop adding separators to nested inline content ([#963](https://github.com/docling-project/docling-core/issues/963)) ([`1517ab7`](https://github.com/docling-project/docling-core/commit/1517ab72757163d751750b42c87c4049290bd166))
* **doclang:** Read a checkbox's text as the run after it, verbatim ([#955](https://github.com/docling-project/docling-core/issues/955)) ([`98218df`](https://github.com/docling-project/docling-core/commit/98218dffa1c6cc63390c34dd6972e0a19997e6c9))
* **doclang:** Map notes and invisible layers to DocLang values ([#800](https://github.com/docling-project/docling-core/issues/800)) ([`2dc4c9f`](https://github.com/docling-project/docling-core/commit/2dc4c9f511269eb39be5aad84b838f7bb179142e))

## [v2.105.0](https://github.com/docling-project/docling-core/releases/tag/v2.105.0) - 2026-10-27

### Feature

* Support Python 3.15 ([#911](https://github.com/docling-project/docling-core/issues/911)) ([`b501ec8`](https://github.com/docling-project/docling-core/commit/b501ec8011181db4a08a45b27a47fe7f66814cbe))

### Fix

* **dclq:** Use typer's vendored click; allow typer 0.27 ([#928](https://github.com/docling-project/docling-core/issues/928)) ([`e810e29`](https://github.com/docling-project/docling-core/commit/e810e290c4093f6467859baa7f278151f43f478c))
* Preserve rich heading context in hierarchical chunks ([#924](https://github.com/docling-project/docling-core/issues/924)) ([`5634f7c`](https://github.com/docling-project/docling-core/commit/5634f7cd5d86f990cb8d2909dab5c087dcd9cc6a))
* **serializer:** Serialize table footnotes in Markdown and HTML ([#675](https://github.com/docling-project/docling-core/issues/675)) ([`ba6a6ca`](https://github.com/docling-project/docling-core/commit/ba6a6ca5d77d4e81031f43f6a1e7e6ee482f3c1b))

## [v2.104.0](https://github.com/docling-project/docling-core/releases/tag/v2.104.0) - 2026-10-22

### Feature

* **doclang:** Add partial DocLang 0.8 support with multiple captions ([#880](https://github.com/docling-project/docling-core/issues/880)) ([`1707a2d`](https://github.com/docling-project/docling-core/commit/1707a2dda4235dad1daba2e166701bc39e4cf5f3))

### Fix

* **serializer:** Escape hyperlink destinations and skip unsupported schemes ([#920](https://github.com/docling-project/docling-core/issues/920)) ([`0aca4e5`](https://github.com/docling-project/docling-core/commit/0aca4e559441c33513d3b1131c3352bd2fe1fc79))
* **html:** Escape code text and restore non-MathML block formula fallback ([#894](https://github.com/docling-project/docling-core/issues/894)) ([`50dc473`](https://github.com/docling-project/docling-core/commit/50dc47320deac11f093f9731325f36e8369323ea))
* Support Pillow 13 and integer PNG exports ([#907](https://github.com/docling-project/docling-core/issues/907)) ([`e1b282a`](https://github.com/docling-project/docling-core/commit/e1b282ab8d61b19f458c99ef7d6549f6a03fb86f))

## [v2.103.1](https://github.com/docling-project/docling-core/releases/tag/v2.103.1) - 2026-10-20

### Fix

* **markdown:** Fence code longer than any backtick run inside it ([#867](https://github.com/docling-project/docling-core/issues/867)) ([`1ab3af3`](https://github.com/docling-project/docling-core/commit/1ab3af3d7e5a75770baac3113574f52cfc871dd3))
* **webvtt:** Ignore tags that are not cue spans instead of dropping the cue ([#896](https://github.com/docling-project/docling-core/issues/896)) ([`29c740f`](https://github.com/docling-project/docling-core/commit/29c740fd4cb9b5604687d3d897de3da172273cc6))
* **markdown:** Cap section header depth at six heading levels ([#872](https://github.com/docling-project/docling-core/issues/872)) ([`4422110`](https://github.com/docling-project/docling-core/commit/44221107646cd6f19cd72538ae41c5c8554f40b8))
* Reject DAG-shaped documents and oversized tables to prevent DoS ([#899](https://github.com/docling-project/docling-core/issues/899)) ([`67c5109`](https://github.com/docling-project/docling-core/commit/67c51098b9194ee4fec7e57d5a2ff2d523b950af))

## [v2.103.0](https://github.com/docling-project/docling-core/releases/tag/v2.103.0) - 2026-10-19

### Feature

* Accept calendar MIME types in DocumentOrigin ([#892](https://github.com/docling-project/docling-core/issues/892)) ([`6b1ef55`](https://github.com/docling-project/docling-core/commit/6b1ef556f16a877e835b409c1e8c799d8f68f1f1))

### Fix

* Gate all local image reads behind allow_image_file_uri ([#900](https://github.com/docling-project/docling-core/issues/900)) ([`f952fc5`](https://github.com/docling-project/docling-core/commit/f952fc5d4c68fb673043c7c9f9c4390052959517))
* **origin:** Accept application/zip MIME type ([#891](https://github.com/docling-project/docling-core/issues/891)) ([`4845666`](https://github.com/docling-project/docling-core/commit/48456664ad2b1ce8cca56134e7a16e95cd39af2f))
* Accept the .cv MIME type in DocumentOrigin ([#898](https://github.com/docling-project/docling-core/issues/898)) ([`cb95ecb`](https://github.com/docling-project/docling-core/commit/cb95ecbe49908b62c022e29e6290fe4aaa9b00f5))
* **chunker:** Respect contextualized table token limits ([#690](https://github.com/docling-project/docling-core/issues/690)) ([`2e7f5d5`](https://github.com/docling-project/docling-core/commit/2e7f5d501fecb570c38ac7a100d00598fe22aa1d))
* **html:** Put formatting and hyperlinks inside the `<p>` and `<hN>` tags ([#879](https://github.com/docling-project/docling-core/issues/879)) ([`3543306`](https://github.com/docling-project/docling-core/commit/35433063aee81d2c5268712e81b58aab02a91c64))
* **types_doc:** Deduplicate row indices in TableData.remove_rows ([#834](https://github.com/docling-project/docling-core/issues/834)) ([`fdc66b3`](https://github.com/docling-project/docling-core/commit/fdc66b38dc676a0ace1854bd3f2f5c4d49d35520))

## [v2.102.0](https://github.com/docling-project/docling-core/releases/tag/v2.102.0) - 2026-10-18

### Feature

* **serializer:** Add LaTeX meta serialization, fix legacy annotation warnings ([#871](https://github.com/docling-project/docling-core/issues/871)) ([`a2bf024`](https://github.com/docling-project/docling-core/commit/a2bf024b43916cd0a43b330fb0510abb262214fe))

### Fix

* **webvtt:** Keep the text of unclosed spans and ignore stray end tags ([#875](https://github.com/docling-project/docling-core/issues/875)) ([`46a38aa`](https://github.com/docling-project/docling-core/commit/46a38aa8b13f8f463ea83eede93bfebf72b0781e))
* Keep row headers flagged as column_header out of dataframe column names ([#767](https://github.com/docling-project/docling-core/issues/767)) ([`d65c914`](https://github.com/docling-project/docling-core/commit/d65c9140bf893e613a361270f451f0daad8a576c))
* **doclang:** Preserve mixed-content text-like hosts and their caption rendering ([#865](https://github.com/docling-project/docling-core/issues/865)) ([`bb2adcd`](https://github.com/docling-project/docling-core/commit/bb2adcde3de4b0cafb141c841b666e61c203a73e))
* **doc:** Export field regions and items by default ([#864](https://github.com/docling-project/docling-core/issues/864)) ([`cbb86ff`](https://github.com/docling-project/docling-core/commit/cbb86ffce762910267b4d0c6adca66d1d2adf01c))
* **doclang:** Keep key/value locations of a field region in an inline group ([#866](https://github.com/docling-project/docling-core/issues/866)) ([`2708bf6`](https://github.com/docling-project/docling-core/commit/2708bf6085fb079aa10112b2f5623445ada24899))
* **html:** Encode referenced image URIs like the Markdown serializer ([#772](https://github.com/docling-project/docling-core/issues/772)) ([`18f1ad1`](https://github.com/docling-project/docling-core/commit/18f1ad17fd3c2498db2013b8911695a41d92e6c9))
* **serializer:** Repeat the text of a column-spanning RichTableCell in every column ([#857](https://github.com/docling-project/docling-core/issues/857)) ([`642f20f`](https://github.com/docling-project/docling-core/commit/642f20f3b894de9f55f856b9caa2b0ef06d787fa))
* **scripts:** Correct the schema-snapshot capture and the test-data gen flag ([#842](https://github.com/docling-project/docling-core/issues/842)) ([`78d954f`](https://github.com/docling-project/docling-core/commit/78d954ff57c2af8c04cc4be9d813a621dc5d2db7))
* **doc:** Reject field items with more than one key ([#859](https://github.com/docling-project/docling-core/issues/859)) ([`0d5a7bd`](https://github.com/docling-project/docling-core/commit/0d5a7bdc6eec6138055714756277730f1520ca61))

### Performance

* **chunking:** Make _merge_chunks_with_matching_metadata linear ([#823](https://github.com/docling-project/docling-core/issues/823)) ([`0a90154`](https://github.com/docling-project/docling-core/commit/0a901542b30c40bab2224bc06d4cffd70d839dd3))

## [v2.101.1](https://github.com/docling-project/docling-core/releases/tag/v2.101.1) - 2026-10-08

### Fix

* **file:** Validate all resolved addresses and pin connections to them ([#846](https://github.com/docling-project/docling-core/issues/846)) ([`31c4262`](https://github.com/docling-project/docling-core/commit/31c426227c9a3c7d96abe2bb86c522f595590ce8))

## [v2.101.0](https://github.com/docling-project/docling-core/releases/tag/v2.101.0) - 2026-10-08

### Feature

* **doclang:** Add xsize/ysize to DocLang export and save methods ([#848](https://github.com/docling-project/docling-core/issues/848)) ([`ed26b0a`](https://github.com/docling-project/docling-core/commit/ed26b0a9d3a3c494bfa89ddec6d2ede1f60307a8))
* **doclang:** Support nested custom field values ([#847](https://github.com/docling-project/docling-core/issues/847)) ([`2afbea5`](https://github.com/docling-project/docling-core/commit/2afbea50cf13a8ab12aec1afe844991882b12054))

## [v2.100.0](https://github.com/docling-project/docling-core/releases/tag/v2.100.0) - 2026-10-06

### Feature

* Lenient escape repair on doclang deserialization ([#803](https://github.com/docling-project/docling-core/issues/803)) ([`367ed14`](https://github.com/docling-project/docling-core/commit/367ed14afcd687dd27ad9f824e21a4a4374bc066))
* **doclang:** Add `include_namespace` & `image_mode` options to export & archive saving ([#809](https://github.com/docling-project/docling-core/issues/809)) ([`eac575a`](https://github.com/docling-project/docling-core/commit/eac575a6a26d19353c4ad4a272d4ff0f7ce4c5f6))

### Fix

* **vtt:** Carry millisecond rounding across second/minute/hour boundaries ([#829](https://github.com/docling-project/docling-core/issues/829)) ([`c44fcf8`](https://github.com/docling-project/docling-core/commit/c44fcf84a6d1be45de6a0bfc42910beeb37de0ad))
* **serializer:** Render relative hyperlinks with portable separators ([#780](https://github.com/docling-project/docling-core/issues/780)) ([`cff563f`](https://github.com/docling-project/docling-core/commit/cff563f9fc274e1f602ef153fc4d9ea4d262c6ce))
* Support "application/rtf" MIME type in document validation ([#827](https://github.com/docling-project/docling-core/issues/827)) ([`3e42dba`](https://github.com/docling-project/docling-core/commit/3e42dbac5d496e798f42d7a80fb40e99e5736fce))
* **doclang:** Keep the nested content of float footnotes and captions ([#824](https://github.com/docling-project/docling-core/issues/824)) ([`d7cef4c`](https://github.com/docling-project/docling-core/commit/d7cef4c10a7574c02ba9ea1b02c9c494dfe8b0df))
* **doclang:** Fix deserialization of <text> without element body ([#811](https://github.com/docling-project/docling-core/issues/811)) ([`01c2443`](https://github.com/docling-project/docling-core/commit/01c244358aaeb21d7d1a2398cc4fc0701e9ebc77))
* **doclang:** Don't replay parent children for empty list item bodies ([#820](https://github.com/docling-project/docling-core/issues/820)) ([`bb89daa`](https://github.com/docling-project/docling-core/commit/bb89daa211e76d568f09919ff2da29c7670a54e3))
* **doclang:** Keep label, provenance, layer and leading text of mixed-content elements ([#804](https://github.com/docling-project/docling-core/issues/804)) ([`39aec16`](https://github.com/docling-project/docling-core/commit/39aec1602077304ddf03a8d8f1a3a6cb5dae6f4c))
* Renumber all items on deletion; add opt-in validation rules and repairs ([#810](https://github.com/docling-project/docling-core/issues/810)) ([`61ab797`](https://github.com/docling-project/docling-core/commit/61ab797b904eb68f79eb6229f021b3747099dec6))
* **markdown:** Keep non-ASCII list markers in AUTO mode ([#799](https://github.com/docling-project/docling-core/issues/799)) ([`25ade75`](https://github.com/docling-project/docling-core/commit/25ade75406ab7a809b3296714a84080cf71d173e))

### Performance

* **chunking:** Make _split_by_doc_items linear in the number of doc items ([#808](https://github.com/docling-project/docling-core/issues/808)) ([`e551f14`](https://github.com/docling-project/docling-core/commit/e551f14f5b630e34618f686a89335351c798fb4a))
* Stop building a throwaway serializer for every rich table cell ([#771](https://github.com/docling-project/docling-core/issues/771)) ([`ed78fd3`](https://github.com/docling-project/docling-core/commit/ed78fd36f40ad1a861f244a308bcf0f0f031ce51))

## [v2.99.0](https://github.com/docling-project/docling-core/releases/tag/v2.99.0) - 2026-09-25

### Feature

* Expose raw AcroForm widget state ([#733](https://github.com/docling-project/docling-core/issues/733)) ([`254224c`](https://github.com/docling-project/docling-core/commit/254224ccaae8e17b5cd8e6e7780c1e5cd5036c36))

## [v2.98.1](https://github.com/docling-project/docling-core/releases/tag/v2.98.1) - 2026-09-25

### Fix

* **doclang:** Fix multi-caption/footnote (de)serialization ([#797](https://github.com/docling-project/docling-core/issues/797)) ([`9aa4a53`](https://github.com/docling-project/docling-core/commit/9aa4a535800879f3e922251cc647fb58bf16cda0))
* **webvtt:** Decode cue text escapes and allow them in annotations ([#776](https://github.com/docling-project/docling-core/issues/776)) ([`876e9d8`](https://github.com/docling-project/docling-core/commit/876e9d8852b56a1345cfbba4aaa6baa6dc9941e0))
* **origin:** Accept M4A and MP4 audio MIME types ([#789](https://github.com/docling-project/docling-core/issues/789)) ([`c0e852c`](https://github.com/docling-project/docling-core/commit/c0e852c4490f6087934f96ffba48ec6e4d143736))
* **doclang:** Nest InlineGroup runs inside a TextItem that has its own text ([#752](https://github.com/docling-project/docling-core/issues/752)) ([`7096ba0`](https://github.com/docling-project/docling-core/commit/7096ba0c400cb2843ee11b466c41633088f3caa2))

## [v2.98.0](https://github.com/docling-project/docling-core/releases/tag/v2.98.0) - 2026-09-22

### Feature

* **markdown:** Add caption_placement param to markdown serialization ([#786](https://github.com/docling-project/docling-core/issues/786)) ([`f17ef63`](https://github.com/docling-project/docling-core/commit/f17ef63cc673d9a979bc49f66fe9763fc8e2c993))

## [v2.97.2](https://github.com/docling-project/docling-core/releases/tag/v2.97.2) - 2026-09-21

### Fix

* **doclang:** Honour non-square default_resolution, drop locationless-list artifacts, and scope table-cell text to exclusions ([#785](https://github.com/docling-project/docling-core/issues/785)) ([`8bba310`](https://github.com/docling-project/docling-core/commit/8bba310cc5e1b590c13262c443d286474ff10a81))

## [v2.97.1](https://github.com/docling-project/docling-core/releases/tag/v2.97.1) - 2026-09-18

### Fix

* Doclang serializer for footnotes ([#782](https://github.com/docling-project/docling-core/issues/782)) ([`975c773`](https://github.com/docling-project/docling-core/commit/975c773b39265e6b6841d400f1cccc8eb03530a0))

## [v2.97.0](https://github.com/docling-project/docling-core/releases/tag/v2.97.0) - 2026-09-16

### Feature

* Add artifacts_dir parameter to export_to_markdown and export_to_html ([#552](https://github.com/docling-project/docling-core/issues/552)) ([`1259eba`](https://github.com/docling-project/docling-core/commit/1259eba96b8fefeadc4313f8c1af5c7304c28256))

### Fix

* **serializer:** Keep row-header rows out of the markdown table header block ([#766](https://github.com/docling-project/docling-core/issues/766)) ([`b2a768c`](https://github.com/docling-project/docling-core/commit/b2a768c018827176b3b22b7deda463560fcffcf0))

## [v2.96.1](https://github.com/docling-project/docling-core/releases/tag/v2.96.1) - 2026-09-15

### Fix

* Serialization into DCLX on splitted text across pages ([#775](https://github.com/docling-project/docling-core/issues/775)) ([`ebbc1ed`](https://github.com/docling-project/docling-core/commit/ebbc1ed2d1e273cd372f76c90d74795ac5de926c))
* Add missing dependency on `requests` ([#764](https://github.com/docling-project/docling-core/issues/764)) ([`6073888`](https://github.com/docling-project/docling-core/commit/6073888fb9cac0c3de77a441c7c724620996fb7e))

## [v2.96.0](https://github.com/docling-project/docling-core/releases/tag/v2.96.0) - 2026-09-10

### Feature

* Add DOCLINGCORE_ALLOWED_PRIVATE_IPS setting to allow private IPs ([#608](https://github.com/docling-project/docling-core/issues/608)) ([`864036d`](https://github.com/docling-project/docling-core/commit/864036d54541023957e01877a9ef8d50d21003ed))

### Fix

* **serializer:** Derive markdown table header rows from column_header flags ([#723](https://github.com/docling-project/docling-core/issues/723)) ([`9b23d31`](https://github.com/docling-project/docling-core/commit/9b23d315af336269d74d8445958f844abe9ebf9a))
* Set PNG compression level in OpenCV encoder ([#759](https://github.com/docling-project/docling-core/issues/759)) ([`ee120d4`](https://github.com/docling-project/docling-core/commit/ee120d4834e1b1b6045fd367aabcc3fb40215983))
* **webvtt:** Accept CR line terminator in verify_signature ([#749](https://github.com/docling-project/docling-core/issues/749)) ([`840aba6`](https://github.com/docling-project/docling-core/commit/840aba6b1a8263c7eb8235b83a10809df5d0840a))
* Register AFP MIME types ([#761](https://github.com/docling-project/docling-core/issues/761)) ([`17f1a95`](https://github.com/docling-project/docling-core/commit/17f1a958affeed3d42a314681387f02614ccd6bb))
* Preserve rows under spanning column headers ([#756](https://github.com/docling-project/docling-core/issues/756)) ([`a0949d7`](https://github.com/docling-project/docling-core/commit/a0949d7ded41d4be994bf633ebb949e7767bd41a))

### Performance

* Reuse table grid during dataframe export ([#754](https://github.com/docling-project/docling-core/issues/754)) ([`a1945f7`](https://github.com/docling-project/docling-core/commit/a1945f7d1f7df3e388e5f2d53b00fed428235d43))

## [v2.95.0](https://github.com/docling-project/docling-core/releases/tag/v2.95.0) - 2026-09-04

### Feature

* Added PdfDestination to PdfTableOfContents ([#747](https://github.com/docling-project/docling-core/issues/747)) ([`4631492`](https://github.com/docling-project/docling-core/commit/4631492b6755b93ac88d9a5da2121941c5f7b4c4))

### Fix

* **latex:** Prevent inline-group content from being serialized twice ([#743](https://github.com/docling-project/docling-core/issues/743)) ([`7a6c5a4`](https://github.com/docling-project/docling-core/commit/7a6c5a4114d48b6e945727f4ecd2968bd506e629))
* Strip cue timestamp tags when parsing WebVTT cue text ([#744](https://github.com/docling-project/docling-core/issues/744)) ([`506acea`](https://github.com/docling-project/docling-core/commit/506acea868a8a91f57da73ad06dc93c07fcc92f5))

## [v2.94.1](https://github.com/docling-project/docling-core/releases/tag/v2.94.1) - 2026-09-03

### Fix

* Relaxing transformers versions ([#742](https://github.com/docling-project/docling-core/issues/742)) ([`80f6a87`](https://github.com/docling-project/docling-core/commit/80f6a87562ad67b94a26f80ef5d021f2084f0ff8))

## [v2.94.0](https://github.com/docling-project/docling-core/releases/tag/v2.94.0) - 2026-09-03

### Feature

* Expose json.dumps kwargs in save_as_json ([#725](https://github.com/docling-project/docling-core/issues/725)) ([`c057766`](https://github.com/docling-project/docling-core/commit/c057766c2854b71276ab48d089519acabea3a3e9))

### Fix

* Exclude broken transformers versions ([#741](https://github.com/docling-project/docling-core/issues/741)) ([`9ccdb1e`](https://github.com/docling-project/docling-core/commit/9ccdb1e64427421a4ba1ec0c011fef790563e5dc))
* **tokens:** Normalize inverted bbox in get_location instead of asserting ([#676](https://github.com/docling-project/docling-core/issues/676)) ([`4210158`](https://github.com/docling-project/docling-core/commit/4210158d492f40e1b52d3d8a5ec2c1b6096d4d19))
* **markdown:** Escape referenced figures' filepaths and ensure cross-platform path handling (Windows / POSIX) ([#698](https://github.com/docling-project/docling-core/issues/698)) ([`ccdffa7`](https://github.com/docling-project/docling-core/commit/ccdffa784440aaa164880720855a9490e50e20a5))
* Convert headings to plain text in table cells ([#540](https://github.com/docling-project/docling-core/issues/540)) ([`bdfca5b`](https://github.com/docling-project/docling-core/commit/bdfca5b89eaaf545181d59a2ed55af1804e6ef48))

## [v2.93.0](https://github.com/docling-project/docling-core/releases/tag/v2.93.0) - 2026-09-01

### Feature

* **markdown:** Make image class suppressible ([#726](https://github.com/docling-project/docling-core/issues/726)) ([`dedc35d`](https://github.com/docling-project/docling-core/commit/dedc35da4c99e3ae597423358e5648eb29ee3cad))

### Fix

* Updated the doclang serializer for groups ([#736](https://github.com/docling-project/docling-core/issues/736)) ([`a222564`](https://github.com/docling-project/docling-core/commit/a222564ef884add7be7a753ee2f5ff070f302567))
* **markdown:** Suppress `FieldRegionItem` and `FieldItem` serialization ([#724](https://github.com/docling-project/docling-core/issues/724)) ([`b957d96`](https://github.com/docling-project/docling-core/commit/b957d966d87df51bade148ab1a406b0463a3b92d))

## [v2.92.0](https://github.com/docling-project/docling-core/releases/tag/v2.92.0) - 2026-08-19

### Feature

* **compat:** DoclingDocument downgrade projector system ([#703](https://github.com/docling-project/docling-core/issues/703)) ([`f756342`](https://github.com/docling-project/docling-core/commit/f756342105788217a023b5dc21d45c9b67f82533))

### Fix

* **markdown:** Serialize newlines as GFM hard line breaks ([#721](https://github.com/docling-project/docling-core/issues/721)) ([`289c2e5`](https://github.com/docling-project/docling-core/commit/289c2e50fb63af07960dbda595a89fe5da42b534))
* **chunker:** Forward content layers from serializer params to doc traversal ([#593](https://github.com/docling-project/docling-core/issues/593)) ([`965a6bb`](https://github.com/docling-project/docling-core/commit/965a6bb6a892a7b8d0cbd652e276ac7438d1f0d5))
* **serializer:** Use block-level spacing for page breaks inside lists ([#717](https://github.com/docling-project/docling-core/issues/717)) ([`4252788`](https://github.com/docling-project/docling-core/commit/4252788e6a3bfb04cd0fe98fd678d09d50c3fd18))

### Performance

* Contextualize function() skip excluded fields ([#581](https://github.com/docling-project/docling-core/issues/581)) ([`ec0069c`](https://github.com/docling-project/docling-core/commit/ec0069c6ecee2faefd36e23801a31e00bf490957))

## [v2.91.0](https://github.com/docling-project/docling-core/releases/tag/v2.91.0) - 2026-08-06

### Feature

* Update the add_<...> items with source uniformly ([#711](https://github.com/docling-project/docling-core/issues/711)) ([`f39885b`](https://github.com/docling-project/docling-core/commit/f39885b8c53546eefeb50a8c09fcd30cf9c734d2))

## [v2.90.0](https://github.com/docling-project/docling-core/releases/tag/v2.90.0) - 2026-08-03

### Feature

* Accept EBCDIC MIME types in DocumentOrigin ([#707](https://github.com/docling-project/docling-core/issues/707)) ([`d93e83f`](https://github.com/docling-project/docling-core/commit/d93e83f7f125ac059ecde498e66861c84a0414c0))

## [v2.89.0](https://github.com/docling-project/docling-core/releases/tag/v2.89.0) - 2026-07-31

### Feature

* `dclq` tool ([#696](https://github.com/docling-project/docling-core/issues/696)) ([`cf2ac70`](https://github.com/docling-project/docling-core/commit/cf2ac706323f3c467e91f1f55bc77dbe205808e0))

### Fix

* Relax typer upper bound to <0.27.0 ([#697](https://github.com/docling-project/docling-core/issues/697)) ([`6b8d35f`](https://github.com/docling-project/docling-core/commit/6b8d35ff28395155fb68ac1e03e66c4e0097ee31))
* Preserve literal tag-shaped text in OTSL cells ([#695](https://github.com/docling-project/docling-core/issues/695)) ([`4afc5e6`](https://github.com/docling-project/docling-core/commit/4afc5e67893f8ded99614845612352849adb0b79))

## [v2.88.0](https://github.com/docling-project/docling-core/releases/tag/v2.88.0) - 2026-07-27

### Feature

* Add enable_chart_tables and traverse_pictures to save_as_markdown ([#662](https://github.com/docling-project/docling-core/issues/662)) ([`fb9ffbd`](https://github.com/docling-project/docling-core/commit/fb9ffbd4370e94e7030b3e0826deef1c62c3d27a))

### Fix

* **doclang:** Clamp deep section headers instead of raising ([#688](https://github.com/docling-project/docling-core/issues/688)) ([`b869c67`](https://github.com/docling-project/docling-core/commit/b869c67cf82790453acc9428963d55eb0c9a0280))
* **doclang:** Sanitize XML-illegal text characters ([#687](https://github.com/docling-project/docling-core/issues/687)) ([`26a50ab`](https://github.com/docling-project/docling-core/commit/26a50ab1402e96c9cdeca8093b3c104b6c15087b))
* DocLang deserialization of XML-sensitive OTSL cell content ([#689](https://github.com/docling-project/docling-core/issues/689)) ([`129811f`](https://github.com/docling-project/docling-core/commit/129811fe4959969e4cc91b958c7fc9ba884d288f))
* Accept application/epub+zip mimetype in DocumentOrigin ([#692](https://github.com/docling-project/docling-core/issues/692)) ([`b7a4298`](https://github.com/docling-project/docling-core/commit/b7a4298b4fe2470a97b2b3383d4e9e373e1727b0))
* Lazy load transformers in HybridChunker ([#468](https://github.com/docling-project/docling-core/issues/468)) ([`9ceb266`](https://github.com/docling-project/docling-core/commit/9ceb26665fabf07134c25ceef656bbbe0b7b54c5))

### Documentation

* **page:** Add Field descriptions to page primitives ([#681](https://github.com/docling-project/docling-core/issues/681)) ([`2718ade`](https://github.com/docling-project/docling-core/commit/2718adefc2ef258bfeb34853211f3483a9728558))

## [v2.87.1](https://github.com/docling-project/docling-core/releases/tag/v2.87.1) - 2026-07-15

### Fix

* **doclang:** Enforce image size budgets for archive assets and ImageRef ([#684](https://github.com/docling-project/docling-core/issues/684)) ([`224eeea`](https://github.com/docling-project/docling-core/commit/224eeeab60ca7da9a8febb13e20f3e0f2b70635d))
* **doclang:** Add deserialize size, depth, and element budgets ([#683](https://github.com/docling-project/docling-core/issues/683)) ([`aee0674`](https://github.com/docling-project/docling-core/commit/aee0674a2891ab737cea32c9d412c9d7dd22ee4a))
* **chunker:** Preserve table structure across chunks in markdown ([#678](https://github.com/docling-project/docling-core/issues/678)) ([`7775df1`](https://github.com/docling-project/docling-core/commit/7775df117647f2cd5050021791d4cbc7998e39bb))

## [v2.87.0](https://github.com/docling-project/docling-core/releases/tag/v2.87.0) - 2026-07-11

### Feature

* Split the monolithic `document.py` into focused modules ([#664](https://github.com/docling-project/docling-core/issues/664)) ([`f8a36e9`](https://github.com/docling-project/docling-core/commit/f8a36e9a106e66ce8efab3d0e51fe9dc82525f9e))

### Fix

* **doclang:** Enforce size limits when extracting .dclx archives ([#682](https://github.com/docling-project/docling-core/issues/682)) ([`994881b`](https://github.com/docling-project/docling-core/commit/994881b8d43b91392faed4e296260ef8e5599cbc))
* **deps:** Constrain numpy <2.5.0 and add doclang schematron-saxon to dev ([#669](https://github.com/docling-project/docling-core/issues/669)) ([`e71da6b`](https://github.com/docling-project/docling-core/commit/e71da6bf05b7a6564d0f3b5923f991665c64cbb1))

### Documentation

* Fix typos in docstrings and comments ([#677](https://github.com/docling-project/docling-core/issues/677)) ([`500a6e7`](https://github.com/docling-project/docling-core/commit/500a6e7d12e83f01fc278a359bb9e0cec0cd7161))

## [v2.86.0](https://github.com/docling-project/docling-core/releases/tag/v2.86.0) - 2026-07-03

### Feature

* Add fsspec support ([#444](https://github.com/docling-project/docling-core/issues/444)) ([`be42fce`](https://github.com/docling-project/docling-core/commit/be42fcea2e664cac6c029a5917c6caebf064b91b))

## [v2.85.0](https://github.com/docling-project/docling-core/releases/tag/v2.85.0) - 2026-06-25

### Feature

* **doclang:** Add support for .dclx archive, `<description>`, `<summary>` ([#658](https://github.com/docling-project/docling-core/issues/658)) ([`3704874`](https://github.com/docling-project/docling-core/commit/37048743121078e86614feef5fdaf5de6d2557c0))

### Fix

* **document:** Preserve FloatingItem descendants in _hierarchize() ([#646](https://github.com/docling-project/docling-core/issues/646)) ([`ecb3e84`](https://github.com/docling-project/docling-core/commit/ecb3e84220c3d7a7626c809bac5d32be5b9701fb))

### Performance

* String join instead of concatenation ([#655](https://github.com/docling-project/docling-core/issues/655)) ([`9ba55c2`](https://github.com/docling-project/docling-core/commit/9ba55c24565d7b93920d90c5744c0cc60b69e839))

## [v2.84.0](https://github.com/docling-project/docling-core/releases/tag/v2.84.0) - 2026-06-23

### Feature

* Enable OpenDocument formats in DoclingDocument and allow the serialization of charts ([#654](https://github.com/docling-project/docling-core/issues/654)) ([`dc0fc7d`](https://github.com/docling-project/docling-core/commit/dc0fc7d020c1ed57c17300771e3f36bb8aa6fcb2))

## [v2.83.1](https://github.com/docling-project/docling-core/releases/tag/v2.83.1) - 2026-06-19

### Fix

* Add legacy stubs to unbreak old docling version imports ([#649](https://github.com/docling-project/docling-core/issues/649)) ([`246f131`](https://github.com/docling-project/docling-core/commit/246f131aff7254026072c49e1a3ad48c367900eb))

## [v2.83.0](https://github.com/docling-project/docling-core/releases/tag/v2.83.0) - 2026-06-18

### Feature

* **doclang:** Default `include_version` to `True` ([#642](https://github.com/docling-project/docling-core/issues/642)) ([`34bd98e`](https://github.com/docling-project/docling-core/commit/34bd98eb3d70c1ac1918e8a17e7829a80f0740b4))

### Fix

* Handle page-less documents in table doctags export ([#632](https://github.com/docling-project/docling-core/issues/632)) ([`8ad52a3`](https://github.com/docling-project/docling-core/commit/8ad52a3596fccd2b23deece0fffbbbdb7b41ae77))
* Clamp provenance bboxes and DocLang locations to valid page bounds ([#643](https://github.com/docling-project/docling-core/issues/643)) ([`9dddcf7`](https://github.com/docling-project/docling-core/commit/9dddcf7137eed76fc677903919ec5cfea2dfe7a5))
* Collapse consecutive names in concatenate output ([#645](https://github.com/docling-project/docling-core/issues/645)) ([`6fd2c1a`](https://github.com/docling-project/docling-core/commit/6fd2c1a2477a3494c90eb3fbd4aa52cba65ce6c5))
* **doctags:** Stop extract_inner_text deleting text between < and > ([#627](https://github.com/docling-project/docling-core/issues/627)) ([`7e4a272`](https://github.com/docling-project/docling-core/commit/7e4a2729e37e68306d136f527b4cb82476f5d95a))

### Performance

* Use OpenCV over PIL for PNG encoding in `ImageRef.from_pil` ([#562](https://github.com/docling-project/docling-core/issues/562)) ([`ab3666c`](https://github.com/docling-project/docling-core/commit/ab3666c081c7ae91bcf274400030a47703889bdc))

## [v2.82.0](https://github.com/docling-project/docling-core/releases/tag/v2.82.0) - 2026-06-12

### Feature

* **doclang:** Align with DocLang v0.6, add field region deser. ([#636](https://github.com/docling-project/docling-core/issues/636)) ([`0b76905`](https://github.com/docling-project/docling-core/commit/0b7690509e6e01f4aa342300919e53a115531b51))

## [v2.81.0](https://github.com/docling-project/docling-core/releases/tag/v2.81.0) - 2026-06-10

### Feature

* Make HTTP downloads respect file-size limits and abort early ([#635](https://github.com/docling-project/docling-core/issues/635)) ([`d585a13`](https://github.com/docling-project/docling-core/commit/d585a1377528105b28a0072a587accc27406195f))

### Fix

* Externalize page images in REFERENCED mode for JSON/YAML export ([#634](https://github.com/docling-project/docling-core/issues/634)) ([`7b47b5a`](https://github.com/docling-project/docling-core/commit/7b47b5a50605789d7bfdd72b548cd0d14ea37531))

## [v2.80.0](https://github.com/docling-project/docling-core/releases/tag/v2.80.0) - 2026-06-09

### Feature

* **doclang:** Promote serializer and deserializer ([#633](https://github.com/docling-project/docling-core/issues/633)) ([`5d740c2`](https://github.com/docling-project/docling-core/commit/5d740c260ad680d05596bd6f9dfe4eeb73d408e0))

## [v2.79.0](https://github.com/docling-project/docling-core/releases/tag/v2.79.0) - 2026-06-05

### Feature

* **meta:** Add keywords and topics metadata fields ([#617](https://github.com/docling-project/docling-core/issues/617)) ([`129507e`](https://github.com/docling-project/docling-core/commit/129507ebd2c5f5f68364e6fa6caecca936e2cbf3))

## [v2.78.1](https://github.com/docling-project/docling-core/releases/tag/v2.78.1) - 2026-06-04

### Fix

* Pin transformers<5.9.0 to solve MPS issue ([#625](https://github.com/docling-project/docling-core/issues/625)) ([`d441e6e`](https://github.com/docling-project/docling-core/commit/d441e6ece33f1534c207fca19aa519f370c68d40))
* Reject unsupported URL schemes ([#604](https://github.com/docling-project/docling-core/issues/604)) ([`701c0ce`](https://github.com/docling-project/docling-core/commit/701c0ce5d14e57c19e030aff8fb1d335bf2431a7))

## [v2.78.0](https://github.com/docling-project/docling-core/releases/tag/v2.78.0) - 2026-05-29

### Feature

* Support vertical orientation in TableData row/column bounding boxes ([#622](https://github.com/docling-project/docling-core/issues/622)) ([`c1c9ea8`](https://github.com/docling-project/docling-core/commit/c1c9ea80a58feea6c11378d9c54ea02479da0c78))

### Fix

* **html-serializer:** Emit XHTML-compatible metadata attributes ([#613](https://github.com/docling-project/docling-core/issues/613)) ([`b20b567`](https://github.com/docling-project/docling-core/commit/b20b5677c06ea8cd5b025737e4621f92c6c6c020))
* **chunking:** Handle empty TripletTableSerializer output without consuming children ([#596](https://github.com/docling-project/docling-core/issues/596)) ([`507df71`](https://github.com/docling-project/docling-core/commit/507df717c1e63e54de693cc164a2ae051e00e7f6))

## [v2.77.1](https://github.com/docling-project/docling-core/releases/tag/v2.77.1) - 2026-05-26

### Fix

* Render RichTableCell descendants inside the cell ([#621](https://github.com/docling-project/docling-core/issues/621)) ([`01f8d03`](https://github.com/docling-project/docling-core/commit/01f8d03cda09ccb5ea0ba2c8c65cffd1858bdada))

## [v2.77.0](https://github.com/docling-project/docling-core/releases/tag/v2.77.0) - 2026-05-19

### Feature

* Extending BaseMeta with language and entities for docling-agent ([#611](https://github.com/docling-project/docling-core/issues/611)) ([`9187158`](https://github.com/docling-project/docling-core/commit/9187158ef81fc4ae8e38c02e8466c78ad03dfd31))

## [v2.76.0](https://github.com/docling-project/docling-core/releases/tag/v2.76.0) - 2026-05-18

### Feature

* Updated the table visualization ([#615](https://github.com/docling-project/docling-core/issues/615)) ([`b6c3d6f`](https://github.com/docling-project/docling-core/commit/b6c3d6fb1463df7d9d353028ea36d669fff1293e))

## [v2.75.0](https://github.com/docling-project/docling-core/releases/tag/v2.75.0) - 2026-05-12

### Feature

* Updated the HTML serialization ([#609](https://github.com/docling-project/docling-core/issues/609)) ([`014948b`](https://github.com/docling-project/docling-core/commit/014948b0e86b34af36843479773ab2d7718bf7df))

### Fix

* **DocLang:** Fix chemistry serialization. ([#607](https://github.com/docling-project/docling-core/issues/607)) ([`48c5b97`](https://github.com/docling-project/docling-core/commit/48c5b97593defb632405b8351b1ba73dc5b057b6))

### Documentation

* **security:** Document security processes ([#606](https://github.com/docling-project/docling-core/issues/606)) ([`6a6512e`](https://github.com/docling-project/docling-core/commit/6a6512ebe48e88974117dcecbb29d41b66b9f8d0))

## [v2.74.1](https://github.com/docling-project/docling-core/releases/tag/v2.74.1) - 2026-04-22

### Fix

* Refine ImageRef URI handling ([#595](https://github.com/docling-project/docling-core/issues/595)) ([`2087d0f`](https://github.com/docling-project/docling-core/commit/2087d0f362619be71df50ad4bf3d0a975e15108b))
* **doclang:** Default DoclangDeserializer to page 1 ([#590](https://github.com/docling-project/docling-core/issues/590)) ([`048f172`](https://github.com/docling-project/docling-core/commit/048f1720f6b7cbe939974918c93c44d0bebd6f4b))
* Refine remote filename handling ([#591](https://github.com/docling-project/docling-core/issues/591)) ([`473fbac`](https://github.com/docling-project/docling-core/commit/473fbacfb938eaad4ff2136ff3860043473e3595))

## [v2.74.0](https://github.com/docling-project/docling-core/releases/tag/v2.74.0) - 2026-04-17

### Feature

* **serializer:** Add MsExcelMarkdownDocSerializer for sheet-name headings ([#587](https://github.com/docling-project/docling-core/issues/587)) ([`9dc882d`](https://github.com/docling-project/docling-core/commit/9dc882dc48712640fb02f63bfc1be21170ffd0b3))
* DocChunk expansion ([#549](https://github.com/docling-project/docling-core/issues/549)) ([`f2a6186`](https://github.com/docling-project/docling-core/commit/f2a61868d4c6804fb25d02194389b699132b9670))

### Fix

* **DocLang:** Fix chemistry serialization ([#584](https://github.com/docling-project/docling-core/issues/584)) ([`b72af12`](https://github.com/docling-project/docling-core/commit/b72af126b7bed7dcb410efcf7df55ebcdf8f89ce))
* Prevent numeric precision loss in Markdown table serialization ([#588](https://github.com/docling-project/docling-core/issues/588)) ([`6cbdee9`](https://github.com/docling-project/docling-core/commit/6cbdee9626f14c79743b1ca8e4046e03e3aa967f))

## [v2.73.0](https://github.com/docling-project/docling-core/releases/tag/v2.73.0) - 2026-04-09

### Feature

* **ouline:** Extend OutlineDocSerializer with filtering capabilities ([#580](https://github.com/docling-project/docling-core/issues/580)) ([`18f5738`](https://github.com/docling-project/docling-core/commit/18f573899b70e3999371e5ed1e24adafdb7950de))
* Add latex and Tikz as codelabels ([#579](https://github.com/docling-project/docling-core/issues/579)) ([`46a9b5a`](https://github.com/docling-project/docling-core/commit/46a9b5a3292c60aed821ca28795f8e3577e84ea4))

### Documentation

* Fixes a typo in CONTRIBUTING.md ([#582](https://github.com/docling-project/docling-core/issues/582)) ([`7d8c9db`](https://github.com/docling-project/docling-core/commit/7d8c9db2a7af3bac4bfd6683640d7138a916ebf2))

## [v2.72.0](https://github.com/docling-project/docling-core/releases/tag/v2.72.0) - 2026-04-07

### Feature

* **Doclang:** Add newline handling ([#575](https://github.com/docling-project/docling-core/issues/575)) ([`00c3bb2`](https://github.com/docling-project/docling-core/commit/00c3bb223d2cd6486ecef59b5f616ae6091d6b0c))
* Add transforms in the hierarchy ([#572](https://github.com/docling-project/docling-core/issues/572)) ([`f20068d`](https://github.com/docling-project/docling-core/commit/f20068db9183c33235ffdfa32665dc3d829f8f95))

## [v2.71.0](https://github.com/docling-project/docling-core/releases/tag/v2.71.0) - 2026-03-30

### Feature

* Add code representation meta field ([#573](https://github.com/docling-project/docling-core/issues/573)) ([`0bd5d8e`](https://github.com/docling-project/docling-core/commit/0bd5d8e649d0b6ab964e343a02d72c393c731ddd))
* **Doclang:** Add content layer support ([#568](https://github.com/docling-project/docling-core/issues/568)) ([`fe9bbfb`](https://github.com/docling-project/docling-core/commit/fe9bbfbb0f9eeae827c0bae8da1ba245415d20d4))
* Add handwriting support ([#561](https://github.com/docling-project/docling-core/issues/561)) ([`fb3b603`](https://github.com/docling-project/docling-core/commit/fb3b603bc41533873633f6f8672a1a29e8195029))

### Fix

* **Doclang:** Improve checkbox serialization & deserialization ([#570](https://github.com/docling-project/docling-core/issues/570)) ([`c9b5152`](https://github.com/docling-project/docling-core/commit/c9b51520d29ffd59e5c9b31c1af8ac55f20bb578))
* **Doclang:** Fix serialization order in text items ([#571](https://github.com/docling-project/docling-core/issues/571)) ([`a1535bc`](https://github.com/docling-project/docling-core/commit/a1535bc1d849941c7296314a8ee7c398ecca76c0))
* Extend validation to address duplicate refs ([#565](https://github.com/docling-project/docling-core/issues/565)) ([`0cfb663`](https://github.com/docling-project/docling-core/commit/0cfb663275d283a5ad6bbd9154c7cd1cd4e99de8))
* **Doclang:** Fix group serialization ([#566](https://github.com/docling-project/docling-core/issues/566)) ([`159eb8f`](https://github.com/docling-project/docling-core/commit/159eb8f02191a066bd11aac7526b94b1d18e51e3))
* Repair table children when rich table cells break hierarchy ([#563](https://github.com/docling-project/docling-core/issues/563)) ([`b65dd24`](https://github.com/docling-project/docling-core/commit/b65dd242126ff42f258cd3a08954b8b8b158c010))

## [v2.70.2](https://github.com/docling-project/docling-core/releases/tag/v2.70.2) - 2026-03-20

### Fix

* **Doclang:** Suppress empty elements in Doclang serialization ([#554](https://github.com/docling-project/docling-core/issues/554)) ([`91ee7e2`](https://github.com/docling-project/docling-core/commit/91ee7e230285e6c903bab2f587f71bc4530faab9))
* Expose traverse_pictures in export_to_markdown and export_to_text ([#557](https://github.com/docling-project/docling-core/issues/557)) ([`3e030ed`](https://github.com/docling-project/docling-core/commit/3e030edc6fdf97eb5454e06e0492ab24640930cb))
* Sync picture classification enums with DocumentFigureClassifier-v2.0 model ([#529](https://github.com/docling-project/docling-core/issues/529)) ([`f97ec83`](https://github.com/docling-project/docling-core/commit/f97ec83f67f746418eac0c021f58ee44fc35b317))

## [v2.70.1](https://github.com/docling-project/docling-core/releases/tag/v2.70.1) - 2026-03-17

### Fix

* **markdown:** Remove assert statements to support Python optimization mode ([#548](https://github.com/docling-project/docling-core/issues/548)) ([`0a3b278`](https://github.com/docling-project/docling-core/commit/0a3b2787e04259d8f2be4813b289aa1fe0aaa734))
* Improve rich table cell validation ([#550](https://github.com/docling-project/docling-core/issues/550)) ([`c57e50a`](https://github.com/docling-project/docling-core/commit/c57e50ac43e977ce86a78bd6d8ca5db9d17c503f))

## [v2.70.0](https://github.com/docling-project/docling-core/releases/tag/v2.70.0) - 2026-03-13

### Feature

* Introduce field data model incl. Doclang serialization ([#519](https://github.com/docling-project/docling-core/issues/519)) ([`b93d5a3`](https://github.com/docling-project/docling-core/commit/b93d5a3920353736c2436e1d5a36010d12f46866))
* Make an experimental outline serializer ([#415](https://github.com/docling-project/docling-core/issues/415)) ([`8d7859e`](https://github.com/docling-project/docling-core/commit/8d7859eeecd8be2680550894dcebc0ab2c98a8d4))
* Profile a document or collection ([#511](https://github.com/docling-project/docling-core/issues/511)) ([`af50f1c`](https://github.com/docling-project/docling-core/commit/af50f1cb079ca5b1bd1e4d609bf01494f2145be6))
* Split html table to headers and body ([#532](https://github.com/docling-project/docling-core/issues/532)) ([`b435090`](https://github.com/docling-project/docling-core/commit/b435090fdfa27eef65c8d615ef19e8b074a04df0))
* Handle wide table outliers with LineBasedTokenChunker ([#536](https://github.com/docling-project/docling-core/issues/536)) ([`e00125c`](https://github.com/docling-project/docling-core/commit/e00125c47760e3388cc8b860671738965f52a2d4))

## [v2.69.0](https://github.com/docling-project/docling-core/releases/tag/v2.69.0) - 2026-03-09

### Feature

* Loosen dependency version constraints ([#534](https://github.com/docling-project/docling-core/issues/534)) ([`4eb0d20`](https://github.com/docling-project/docling-core/commit/4eb0d20d0455952e55f6639b0ca96a7a448453f0))

## [v2.68.0](https://github.com/docling-project/docling-core/releases/tag/v2.68.0) - 2026-03-07

### Feature

* Add plain-text serializer ([#522](https://github.com/docling-project/docling-core/issues/522)) ([`e363c95`](https://github.com/docling-project/docling-core/commit/e363c951d8b67b67a23e7bd4a7d92969a7875a33))

### Fix

* Prevent infinite loop in LineBasedTokenChunker with unbreakable tokens ([#533](https://github.com/docling-project/docling-core/issues/533)) ([`a661bb1`](https://github.com/docling-project/docling-core/commit/a661bb10cb46a7b8ce338773e6e95e558b96d669))

## [v2.67.1](https://github.com/docling-project/docling-core/releases/tag/v2.67.1) - 2026-03-05

### Fix

* Prevent hang in export_to_markdown() on nested RichTableCells ([#525](https://github.com/docling-project/docling-core/issues/525)) ([`2debe08`](https://github.com/docling-project/docling-core/commit/2debe0836fb0365e36d2b6e5b0e1c409c85f6ecb))

## [v2.67.0](https://github.com/docling-project/docling-core/releases/tag/v2.67.0) - 2026-03-04

### Feature

* Table aware chunking ([#527](https://github.com/docling-project/docling-core/issues/527)) ([`ea359bc`](https://github.com/docling-project/docling-core/commit/ea359bcc63e0cc25d323374a234e13142adf9110))

## [v2.66.0](https://github.com/docling-project/docling-core/releases/tag/v2.66.0) - 2026-02-26

### Feature

* Add WebVTT export and save functionality ([#523](https://github.com/docling-project/docling-core/issues/523)) ([`b8ef7ba`](https://github.com/docling-project/docling-core/commit/b8ef7bad1b7281aca0cc4b8534da62f487da6c8b))

### Fix

* Rich table triplet serialization ([#425](https://github.com/docling-project/docling-core/issues/425)) ([`c566268`](https://github.com/docling-project/docling-core/commit/c566268e0a3f681de0e3394446b54edaecf53b4a))
* Support single-column table default serialization ([#526](https://github.com/docling-project/docling-core/issues/526)) ([`73b0757`](https://github.com/docling-project/docling-core/commit/73b07572cf7fbcf8b011c0280dc4b5281243350b))

## [v2.65.2](https://github.com/docling-project/docling-core/releases/tag/v2.65.2) - 2026-02-23

### Fix

* Accept relative URIs in PdfHyperlink without validation failure ([#520](https://github.com/docling-project/docling-core/issues/520)) ([`6032c7c`](https://github.com/docling-project/docling-core/commit/6032c7c175036755e18aedbfa4f88d8e29704c02))
* Shift KV/Form graph cell page numbers during DoclingDocument.concatenate ([#521](https://github.com/docling-project/docling-core/issues/521)) ([`6a04db7`](https://github.com/docling-project/docling-core/commit/6a04db77aa880a9c4e1fb7cec3b29f55c8cfed85))
* **chunker:** Propagate 'traverse_pictures' parameter to chunker ([#518](https://github.com/docling-project/docling-core/issues/518)) ([`a3b6e3f`](https://github.com/docling-project/docling-core/commit/a3b6e3fb892e34ef0f1e637171d6ca18e6f05803))

## [v2.65.1](https://github.com/docling-project/docling-core/releases/tag/v2.65.1) - 2026-02-13

### Fix

* Add pdf page widget and hyperlink ([#516](https://github.com/docling-project/docling-core/issues/516)) ([`a63685e`](https://github.com/docling-project/docling-core/commit/a63685e827182462a35700b8bd128a2225227d13))

## [v2.65.0](https://github.com/docling-project/docling-core/releases/tag/v2.65.0) - 2026-02-13

### Feature

* Add hyperlinks and widgets ([#515](https://github.com/docling-project/docling-core/issues/515)) ([`4e47259`](https://github.com/docling-project/docling-core/commit/4e472592ed9aebbd8b86c7091a2dedd7f515bd5a))

### Fix

* **Doclang:** Fix table cell `content` deserialization ([#512](https://github.com/docling-project/docling-core/issues/512)) ([`9ba605d`](https://github.com/docling-project/docling-core/commit/9ba605d225c2eb9c2d27c8729053436770d7a6ae))
* **Doclang:** Align image mode, defaulting to placeholder ([#506](https://github.com/docling-project/docling-core/issues/506)) ([`aec74d4`](https://github.com/docling-project/docling-core/commit/aec74d4eb070cce02ad961c28a6e37e8de8d4982))
* Fix document re-indexing ([#510](https://github.com/docling-project/docling-core/issues/510)) ([`1d969d4`](https://github.com/docling-project/docling-core/commit/1d969d4e378450d6802c39222b1f1c79e8d004ee))
* Switch XML parsing ([#509](https://github.com/docling-project/docling-core/issues/509)) ([`2793dda`](https://github.com/docling-project/docling-core/commit/2793dda9d7a3062a84fdedc8ffb466179a5e9cb7))

## [v2.64.0](https://github.com/docling-project/docling-core/releases/tag/v2.64.0) - 2026-02-09

### Feature

* Add PdfShape to SegmentedPdfPage ([#507](https://github.com/docling-project/docling-core/issues/507)) ([`6adfbda`](https://github.com/docling-project/docling-core/commit/6adfbdacdcfcf459b9f11b23fd95c976550afae9))

### Fix

* **Doclang:** Fix image URI serialization ([#504](https://github.com/docling-project/docling-core/issues/504)) ([`193c25f`](https://github.com/docling-project/docling-core/commit/193c25f0833b6b637fad60ca479db0eedcfe798f))
* **DocTags:** Fix deserialization to populate picture meta fields ([#505](https://github.com/docling-project/docling-core/issues/505)) ([`8005892`](https://github.com/docling-project/docling-core/commit/8005892f6cbde41e94d5a83ba8578e7f37820f4a))

## [v2.63.0](https://github.com/docling-project/docling-core/releases/tag/v2.63.0) - 2026-02-03

### Feature

* Add image to BitMapResource ([#502](https://github.com/docling-project/docling-core/issues/502)) ([`409c83e`](https://github.com/docling-project/docling-core/commit/409c83e32d24d2c7f9c9e5cdba6ab572f6e7e920))

### Fix

* **serialization:** Add 'traverse_pictures' parameter to serializers ([#501](https://github.com/docling-project/docling-core/issues/501)) ([`04cf44b`](https://github.com/docling-project/docling-core/commit/04cf44b2c5870715add3dad2e25df6ee4389d4a4))
* **DocTags:** Fix picture classification deserialization ([#500](https://github.com/docling-project/docling-core/issues/500)) ([`de2b729`](https://github.com/docling-project/docling-core/commit/de2b729617a7c677ca5d9e5f9e2df21e86d4b1a5))
* **Doclang:** Fix checkbox serialization ([#503](https://github.com/docling-project/docling-core/issues/503)) ([`1d8b78c`](https://github.com/docling-project/docling-core/commit/1d8b78cbadb78574c8b4cadaff1df44066ee7add))

## [v2.62.0](https://github.com/docling-project/docling-core/releases/tag/v2.62.0) - 2026-01-30

### Feature

* **IDocTags:** Add rich table support ([#491](https://github.com/docling-project/docling-core/issues/491)) ([`62f8d4d`](https://github.com/docling-project/docling-core/commit/62f8d4d838b17c9969f8da10df075f6ab215bf51))
* Model and serializer for audio tracks ([#426](https://github.com/docling-project/docling-core/issues/426)) ([`c8f3c01`](https://github.com/docling-project/docling-core/commit/c8f3c01a6190a49d7431f800a1a29d30862a8d2b))

### Fix

* **html:** Visualize picture meta as html collapsible ([#497](https://github.com/docling-project/docling-core/issues/497)) ([`fd27df1`](https://github.com/docling-project/docling-core/commit/fd27df1f073a725673bd700355308aa07549cca0))
* **markdown:** Add an option to compact table serialization ([#495](https://github.com/docling-project/docling-core/issues/495)) ([`3b0b909`](https://github.com/docling-project/docling-core/commit/3b0b909c894a37eee980e4f99d675a6de0ff5891))
* **IDocTags:** Fix default location resolution handling ([#492](https://github.com/docling-project/docling-core/issues/492)) ([`549a2f1`](https://github.com/docling-project/docling-core/commit/549a2f1472696bb7055326d5e5eafcf086b6a7bc))

## [v2.61.0](https://github.com/docling-project/docling-core/releases/tag/v2.61.0) - 2026-01-26

### Feature

* Added  parameter to get_row_bounding_boxes and get_column_bounding_boxes ([#490](https://github.com/docling-project/docling-core/issues/490)) ([`577a1a7`](https://github.com/docling-project/docling-core/commit/577a1a7b42f3c6bfb7699fb04dd5ba79757349e7))
* **IDocTags:** Add content wrapping for handling whitespace ([#489](https://github.com/docling-project/docling-core/issues/489)) ([`fdcdfd1`](https://github.com/docling-project/docling-core/commit/fdcdfd1f275c903c01849c60eb0eba54ea1b9453))

### Fix

* **IDocTags:** Align code labels with Linguist ([#484](https://github.com/docling-project/docling-core/issues/484)) ([`e5c0015`](https://github.com/docling-project/docling-core/commit/e5c0015fbeb3d71e391fde1f72fa7034d00f3479))

## [v2.60.2](https://github.com/docling-project/docling-core/releases/tag/v2.60.2) - 2026-01-23

### Fix

* Drop python 3.9 and pin built tree-sitter versions ([#487](https://github.com/docling-project/docling-core/issues/487)) ([`01373c4`](https://github.com/docling-project/docling-core/commit/01373c4aab922d6fc3d49373215d4038eda3fa13))

## [v2.60.1](https://github.com/docling-project/docling-core/releases/tag/v2.60.1) - 2026-01-22

### Fix

* **serialization:** Escape pipe symbol in single cell md serialization ([#485](https://github.com/docling-project/docling-core/issues/485)) ([`334575c`](https://github.com/docling-project/docling-core/commit/334575cd08098b9a07bcfe529a45319a488311e9))

## [v2.60.0](https://github.com/docling-project/docling-core/releases/tag/v2.60.0) - 2026-01-20

### Feature

* **IDocTags:** Add fine-grained content serialization filtering ([#476](https://github.com/docling-project/docling-core/issues/476)) ([`17bd21e`](https://github.com/docling-project/docling-core/commit/17bd21ee14c4e7f9a1fb02591fbe96dc91ed4544))

### Fix

* Fix transparency rendering in all visualizers ([#481](https://github.com/docling-project/docling-core/issues/481)) ([`a6d2be6`](https://github.com/docling-project/docling-core/commit/a6d2be687ee2100093d8b1c85e88ef8e73f8a588))
* **IDocTags:** Fix `InlineGroup` serialization and deserialization ([#477](https://github.com/docling-project/docling-core/issues/477)) ([`d9e8d37`](https://github.com/docling-project/docling-core/commit/d9e8d37a91db0112e3acb7c2bd13825d17d65130))

## [v2.59.0](https://github.com/docling-project/docling-core/releases/tag/v2.59.0) - 2026-01-12

### Feature

* **IDocTags:** Add XML escape modes ([#471](https://github.com/docling-project/docling-core/issues/471)) ([`0c9c70d`](https://github.com/docling-project/docling-core/commit/0c9c70db76f4882ef29f5dafead5ee982524e6e7))

### Fix

* Make tree-sitter-java-orchard optional ([#475](https://github.com/docling-project/docling-core/issues/475)) ([`980abab`](https://github.com/docling-project/docling-core/commit/980abab95f2651b3cf0ba5705a99ef4a103d80fb))

## [v2.58.1](https://github.com/docling-project/docling-core/releases/tag/v2.58.1) - 2026-01-09

### Fix

* **deps:** Switch to tree-sitter-java-orchard and expand typer compatibility ([#473](https://github.com/docling-project/docling-core/issues/473)) ([`8c330ab`](https://github.com/docling-project/docling-core/commit/8c330ab81a39a2b23bf848e241ee70ef9d24df20))

## [v2.58.0](https://github.com/docling-project/docling-core/releases/tag/v2.58.0) - 2026-01-08

### Feature

* **DocItem:** Add comments field for linking annotations to document… ([#465](https://github.com/docling-project/docling-core/issues/465)) ([`1d2e0c7`](https://github.com/docling-project/docling-core/commit/1d2e0c7ebe8e00ba475635244be67ee31d62b63e))

### Fix

* Skip annotation migration if respective meta present ([#469](https://github.com/docling-project/docling-core/issues/469)) ([`51a01a6`](https://github.com/docling-project/docling-core/commit/51a01a62c99e51b816335d86c52bfdbc52e239f9))

## [v2.57.0](https://github.com/docling-project/docling-core/releases/tag/v2.57.0) - 2025-12-18

### Feature

* Enable heading-only chunks for empty-section headings ([#461](https://github.com/docling-project/docling-core/issues/461)) ([`8b082e9`](https://github.com/docling-project/docling-core/commit/8b082e9b9d8bf7ff82bd0a32f39325052d958f9a))

## [v2.56.0](https://github.com/docling-project/docling-core/releases/tag/v2.56.0) - 2025-12-17

### Feature

* Idoctags serialization and deserialization matching the iso proposal ([#457](https://github.com/docling-project/docling-core/issues/457)) ([`dda9c88`](https://github.com/docling-project/docling-core/commit/dda9c885a30427a72ea005957760f922575018c7))

## [v2.55.0](https://github.com/docling-project/docling-core/releases/tag/v2.55.0) - 2025-12-10

### Feature

* Updating the idoctags serializer ([#450](https://github.com/docling-project/docling-core/issues/450)) ([`9a42a3c`](https://github.com/docling-project/docling-core/commit/9a42a3c860747064092c186fe6c33f05618b4018))

## [v2.54.1](https://github.com/docling-project/docling-core/releases/tag/v2.54.1) - 2025-12-08

### Fix

* Switch meta migration logging to info ([#452](https://github.com/docling-project/docling-core/issues/452)) ([`f8e09ec`](https://github.com/docling-project/docling-core/commit/f8e09ecf69fc161ff6995f782afb7405619a4a2b))

### Documentation

* Minor update to add extras to reflect main readme. ([#448](https://github.com/docling-project/docling-core/issues/448)) ([`b522061`](https://github.com/docling-project/docling-core/commit/b5220616c8207140859f1887a624a305247d0116))

## [v2.54.0](https://github.com/docling-project/docling-core/releases/tag/v2.54.0) - 2025-11-29

### Feature

* Visualize reading-order inside pictures ([#446](https://github.com/docling-project/docling-core/issues/446)) ([`a5e2d2d`](https://github.com/docling-project/docling-core/commit/a5e2d2dcc08aae1a99e62690b72f5ce783fd2b73))
* Add latex serializer ([#445](https://github.com/docling-project/docling-core/issues/445)) ([`76e14fd`](https://github.com/docling-project/docling-core/commit/76e14fdb9728e4b9890166fad4c52edc3ef2cd12))

## [v2.53.0](https://github.com/docling-project/docling-core/releases/tag/v2.53.0) - 2025-11-27

### Feature

* **experimental:** Extend IDocTags tokens ([#439](https://github.com/docling-project/docling-core/issues/439)) ([`aa5c668`](https://github.com/docling-project/docling-core/commit/aa5c668050b93ae4623a7e7be34396e6062aca66))
* Added the Azure Document Intelligence ([#395](https://github.com/docling-project/docling-core/issues/395)) ([`92d60b0`](https://github.com/docling-project/docling-core/commit/92d60b0948972dbe395a85a367755dc1436323df))

### Fix

* Chart title ([#428](https://github.com/docling-project/docling-core/issues/428)) ([`3b253c1`](https://github.com/docling-project/docling-core/commit/3b253c17f00f1c84ab362b4e60101e312427015f))
* Robustify page filtering ([#437](https://github.com/docling-project/docling-core/issues/437)) ([`8bdeaa7`](https://github.com/docling-project/docling-core/commit/8bdeaa7238cab7b9c3d9f533bd110cae55e7611e))
* Markdown serialization of hyperlink with code ([#434](https://github.com/docling-project/docling-core/issues/434)) ([`8feb09f`](https://github.com/docling-project/docling-core/commit/8feb09f1cf6658aadb028f3abedd23a62163deb9))

## [v2.52.0](https://github.com/docling-project/docling-core/releases/tag/v2.52.0) - 2025-11-20

### Feature

* **experimental:** Add new DocTags serializer ([#412](https://github.com/docling-project/docling-core/issues/412)) ([`c9e5fb4`](https://github.com/docling-project/docling-core/commit/c9e5fb4a1ceb1ec0cae8ebae5f3eb844c0a2198a))
* Convert regions into TableData ([#430](https://github.com/docling-project/docling-core/issues/430)) ([`c80b583`](https://github.com/docling-project/docling-core/commit/c80b58369c5bbb1be779a241fee146aa1b3a3685))

## [v2.51.1](https://github.com/docling-project/docling-core/releases/tag/v2.51.1) - 2025-11-14

### Fix

* Improve meta migration ([#422](https://github.com/docling-project/docling-core/issues/422)) ([`bc0e96b`](https://github.com/docling-project/docling-core/commit/bc0e96b9dc298d2e96ab2b4ce9faa4165d661b94))
* DoclingDocument model validator should deal with any raw input ([#419](https://github.com/docling-project/docling-core/issues/419)) ([`56b3c42`](https://github.com/docling-project/docling-core/commit/56b3c42c61dbca7e9aa4a44fae18ecaadb482f81))

## [v2.51.0](https://github.com/docling-project/docling-core/releases/tag/v2.51.0) - 2025-11-12

### Feature

* Add code chunking functionality ([#398](https://github.com/docling-project/docling-core/issues/398)) ([`3097645`](https://github.com/docling-project/docling-core/commit/3097645198915a1258cfe6e1d5df3b5f1c79395a))

### Fix

* Improve meta migration and warning handling ([#417](https://github.com/docling-project/docling-core/issues/417)) ([`3d13b02`](https://github.com/docling-project/docling-core/commit/3d13b02756f1c0d1f1ccab5cfbd76f1f888a0dd9))
* Fix import handling of extra dependencies for chunking ([#418](https://github.com/docling-project/docling-core/issues/418)) ([`567d3ad`](https://github.com/docling-project/docling-core/commit/567d3ada57e19b2a738991ae6e49d55dd3301b17))

## [v2.50.1](https://github.com/docling-project/docling-core/releases/tag/v2.50.1) - 2025-11-04

### Fix

* Add JSON to CodeLanguageLabel ([#413](https://github.com/docling-project/docling-core/issues/413)) ([`09ef91c`](https://github.com/docling-project/docling-core/commit/09ef91c27285f3bdd4f41c935fd49685ff26524b))

## [v2.50.0](https://github.com/docling-project/docling-core/releases/tag/v2.50.0) - 2025-10-30

### Feature

* Add metadata model hierarchy ([#408](https://github.com/docling-project/docling-core/issues/408)) ([`2ee3cac`](https://github.com/docling-project/docling-core/commit/2ee3cacdd640414a3e9a8b861a15c4baba6f1d06))
* Add split view & YAML support to CLI viewer ([#407](https://github.com/docling-project/docling-core/issues/407)) ([`a3feae0`](https://github.com/docling-project/docling-core/commit/a3feae0a1e4b8adfe05009f7a12e648e8aedd149))
* New picture classes for doctags ([#404](https://github.com/docling-project/docling-core/issues/404)) ([`ada4068`](https://github.com/docling-project/docling-core/commit/ada4068e7a1b3b32e6dcda93658fae8b98ddfb4d))

## [v2.49.0](https://github.com/docling-project/docling-core/releases/tag/v2.49.0) - 2025-10-16

### Feature

* Python 3.14 compatibility ([#403](https://github.com/docling-project/docling-core/issues/403)) ([`47b70d3`](https://github.com/docling-project/docling-core/commit/47b70d3c246f7aa8fe4967cbad07660c15d0b505))
* Rendering of checkboxes in markdown ([#381](https://github.com/docling-project/docling-core/issues/381)) ([`abfa81f`](https://github.com/docling-project/docling-core/commit/abfa81f0651e70c1b3bc479f5621f706d66f0cbd))

## [v2.48.4](https://github.com/docling-project/docling-core/releases/tag/v2.48.4) - 2025-10-01

### Fix

* Switch to safe YAML loader ([#396](https://github.com/docling-project/docling-core/issues/396)) ([`3e8d628`](https://github.com/docling-project/docling-core/commit/3e8d628eeeae50f0f8f239c8c7fea773d065d80c))

## [v2.48.3](https://github.com/docling-project/docling-core/releases/tag/v2.48.3) - 2025-09-29

### Fix

* Pin larger range of typer ([#394](https://github.com/docling-project/docling-core/issues/394)) ([`26d21e3`](https://github.com/docling-project/docling-core/commit/26d21e3b522998b2bb30519265764aac5d8d0515))

## [v2.48.2](https://github.com/docling-project/docling-core/releases/tag/v2.48.2) - 2025-09-22

### Fix

* Expose escape_html param to DoclingDocument md serialization ([#388](https://github.com/docling-project/docling-core/issues/388)) ([`dd6ebc3`](https://github.com/docling-project/docling-core/commit/dd6ebc34402ee0b7d3a6d23fd00828bed2111870))

## [v2.48.1](https://github.com/docling-project/docling-core/releases/tag/v2.48.1) - 2025-09-11

### Fix

* **markdown:** Fix single-row table serialization ([#385](https://github.com/docling-project/docling-core/issues/385)) ([`9df7208`](https://github.com/docling-project/docling-core/commit/9df72083c077e328dc4e9c05d2f2c09c7947b43b))

## [v2.48.0](https://github.com/docling-project/docling-core/releases/tag/v2.48.0) - 2025-09-09

### Feature

* Introduction of fillable TableCell ([#384](https://github.com/docling-project/docling-core/issues/384)) ([`b13267f`](https://github.com/docling-project/docling-core/commit/b13267f18be165091149e99c145ec4de42f72e71))
* Add support for heading with inline in HTML & DocTags ([#379](https://github.com/docling-project/docling-core/issues/379)) ([`b60ac19`](https://github.com/docling-project/docling-core/commit/b60ac192ef7b31574c2b3b55be9e9a00fd6c8479))

### Fix

* Add `doc` param to all `export_to_dataframe()` calls ([#380](https://github.com/docling-project/docling-core/issues/380)) ([`0512f44`](https://github.com/docling-project/docling-core/commit/0512f4473dfc4827bf2ff3fa5f70116ed916b39c))
* Fix handling of generic groups in rich table cells ([#383](https://github.com/docling-project/docling-core/issues/383)) ([`2dc57c1`](https://github.com/docling-project/docling-core/commit/2dc57c1769e9e269e6afd05fc559d924799247cc))

## [v2.47.0](https://github.com/docling-project/docling-core/releases/tag/v2.47.0) - 2025-09-02

### Feature

* Add page filtering to DoclingDocument ([#378](https://github.com/docling-project/docling-core/issues/378)) ([`9dc526d`](https://github.com/docling-project/docling-core/commit/9dc526de532873b056749450197dcacd6c0c4bd6))

## [v2.46.0](https://github.com/docling-project/docling-core/releases/tag/v2.46.0) - 2025-09-01

### Feature

* Add rich table cells ([#368](https://github.com/docling-project/docling-core/issues/368)) ([`1d04154`](https://github.com/docling-project/docling-core/commit/1d04154378311a5268f50eaeadebe0a07ff93b06))

### Fix

* Fix text dir attribute ([#281](https://github.com/docling-project/docling-core/issues/281)) ([`3f25267`](https://github.com/docling-project/docling-core/commit/3f25267d56e6178648c5a1c6e4e8504781824000))
* Use in-OTSL DocTags for rich table cells ([#375](https://github.com/docling-project/docling-core/issues/375)) ([`b2095b3`](https://github.com/docling-project/docling-core/commit/b2095b31deb6f017845053b04916a7bf1393f3f6))

### Performance

* Cache grid property in HTMLTableSerializer ([#373](https://github.com/docling-project/docling-core/issues/373)) ([`339bbd4`](https://github.com/docling-project/docling-core/commit/339bbd424958b8310283d976bc831bb522cebe18))

## [v2.45.0](https://github.com/docling-project/docling-core/releases/tag/v2.45.0) - 2025-08-20

### Feature

* Add document concatenation ([#365](https://github.com/docling-project/docling-core/issues/365)) ([`99eabb3`](https://github.com/docling-project/docling-core/commit/99eabb3b01dceb6ec907ecee993d73adcc825398))

### Fix

* Add forward slashes to singleton tags ([#369](https://github.com/docling-project/docling-core/issues/369)) ([`23badf2`](https://github.com/docling-project/docling-core/commit/23badf2a1d8fcd3b020511da0c8f4442e78d7011))

## [v2.44.2](https://github.com/docling-project/docling-core/releases/tag/v2.44.2) - 2025-08-14

### Fix

* **HTML:** Fix nested list serialization edge cases ([#367](https://github.com/docling-project/docling-core/issues/367)) ([`807d972`](https://github.com/docling-project/docling-core/commit/807d972f05383fc1446bc36561244e0bb79b7eb4))

## [v2.44.1](https://github.com/docling-project/docling-core/releases/tag/v2.44.1) - 2025-07-30

### Fix

* Referenced artifacts relative to the document location ([#361](https://github.com/docling-project/docling-core/issues/361)) ([`5afa99e`](https://github.com/docling-project/docling-core/commit/5afa99e028f9746cbb56218be066fa6ac5dc29db))

## [v2.44.0](https://github.com/docling-project/docling-core/releases/tag/v2.44.0) - 2025-07-28

### Feature

* Key-value visualizer ([#360](https://github.com/docling-project/docling-core/issues/360)) ([`0f7ca77`](https://github.com/docling-project/docling-core/commit/0f7ca77ccfd99fb4ff91714faf5f397457658865))

## [v2.43.1](https://github.com/docling-project/docling-core/releases/tag/v2.43.1) - 2025-07-23

### Fix

* LayoutVisualizer should traverse pictures ([#358](https://github.com/docling-project/docling-core/issues/358)) ([`f9b3b49`](https://github.com/docling-project/docling-core/commit/f9b3b499dea3a3564aa23ebdf4fe97e5084e42ed))
* HTML serialization of nested lists ([#359](https://github.com/docling-project/docling-core/issues/359)) ([`5a7883c`](https://github.com/docling-project/docling-core/commit/5a7883cee5e823e4ea3bbee53a2ecdd33b92edce))

## [v2.43.0](https://github.com/docling-project/docling-core/releases/tag/v2.43.0) - 2025-07-16

### Feature

* Add page chunking ([#337](https://github.com/docling-project/docling-core/issues/337)) ([`3a0b747`](https://github.com/docling-project/docling-core/commit/3a0b7471bacbea04a0238c1d559a8ac56ed552ea))

### Fix

* Only save applicable page images ([#226](https://github.com/docling-project/docling-core/issues/226)) ([`ebd9147`](https://github.com/docling-project/docling-core/commit/ebd9147cedf44ea6fe6373aee06b1c5f5025ce96))

## [v2.42.0](https://github.com/docling-project/docling-core/releases/tag/v2.42.0) - 2025-07-09

### Feature

* Extend and expose float serialization control ([#353](https://github.com/docling-project/docling-core/issues/353)) ([`c339171`](https://github.com/docling-project/docling-core/commit/c339171517014873f0e56f5bfd7e366abb42d558))
* Additional DoclingDocument methods for use in MCP document manipulation ([#344](https://github.com/docling-project/docling-core/issues/344)) ([`cb59fd3`](https://github.com/docling-project/docling-core/commit/cb59fd39bc8a932b64131cef506a59bb78481aff))

## [v2.41.0](https://github.com/docling-project/docling-core/releases/tag/v2.41.0) - 2025-07-09

### Feature

* Enable precision control in float serialization ([#352](https://github.com/docling-project/docling-core/issues/352)) ([`baa2cc3`](https://github.com/docling-project/docling-core/commit/baa2cc371452c6e1c7086616d092264edc2f2b44))

## [v2.40.0](https://github.com/docling-project/docling-core/releases/tag/v2.40.0) - 2025-07-02

### Feature

* Added different content-layers ([#345](https://github.com/docling-project/docling-core/issues/345)) ([`eb2538e`](https://github.com/docling-project/docling-core/commit/eb2538eb3ac61379c810e09f89885395a835012b))

### Fix

* BoundingRectangle angle computation when in `CoordOrigin.TOPLEFT` ([#347](https://github.com/docling-project/docling-core/issues/347)) ([`9fa0c9f`](https://github.com/docling-project/docling-core/commit/9fa0c9f8bed531a46c165990d255893e12857e82))

## [v2.39.0](https://github.com/docling-project/docling-core/releases/tag/v2.39.0) - 2025-06-27

### Feature

* Remodel lists, add MD & HTML ser. params, enable unset marker ([#339](https://github.com/docling-project/docling-core/issues/339)) ([`14a4fde`](https://github.com/docling-project/docling-core/commit/14a4fdee876a033934d2e5d9d60ba7518c828846))
* Download Google docs and drive files via export url ([#335](https://github.com/docling-project/docling-core/issues/335)) ([`3eeb259`](https://github.com/docling-project/docling-core/commit/3eeb2596c668c5c35d616e1c9e0b66ba9a2eae2f))

## [v2.38.2](https://github.com/docling-project/docling-core/releases/tag/v2.38.2) - 2025-06-25

### Fix

* Add missing mimetypes for asr inputs ([#341](https://github.com/docling-project/docling-core/issues/341)) ([`c2fd20f`](https://github.com/docling-project/docling-core/commit/c2fd20fad7ef0e85ecd2ce16ff10f110d6a6c154))
* Add text direction to export_to_textlines ([#338](https://github.com/docling-project/docling-core/issues/338)) ([`425b191`](https://github.com/docling-project/docling-core/commit/425b191a90ef48c186567ef4c3bfe605938273bb))

## [v2.38.1](https://github.com/docling-project/docling-core/releases/tag/v2.38.1) - 2025-06-20

### Fix

* **markdown:** Add heading formatting, fix code & formula formatting ([#336](https://github.com/docling-project/docling-core/issues/336)) ([`c9374e8`](https://github.com/docling-project/docling-core/commit/c9374e8fe48de8d82a102f7c4f30b9c90370b4ac))

## [v2.38.0](https://github.com/docling-project/docling-core/releases/tag/v2.38.0) - 2025-06-18

### Feature

* **viz:** Add reading order branch numbering, fix cross-page lists ([#334](https://github.com/docling-project/docling-core/issues/334)) ([`78b7962`](https://github.com/docling-project/docling-core/commit/78b796221dd56e151b81828aa102cd4a38ea13b3))
* Add parameter to choose of which pages export the doctags ([#290](https://github.com/docling-project/docling-core/issues/290)) ([`0fd3c1c`](https://github.com/docling-project/docling-core/commit/0fd3c1cbe609d9fe3abe10819ea85a95c29c0e57))

### Fix

* Expose base types consistently ([#332](https://github.com/docling-project/docling-core/issues/332)) ([`2e14a74`](https://github.com/docling-project/docling-core/commit/2e14a74936ab247f5682e5ee1599e9abfdb4f83d))
* **HybridChunker:** Improve long heading handling ([#333](https://github.com/docling-project/docling-core/issues/333)) ([`5c99722`](https://github.com/docling-project/docling-core/commit/5c99722b3817d4a6e8d0f315891156ae4422897c))

## [v2.37.0](https://github.com/docling-project/docling-core/releases/tag/v2.37.0) - 2025-06-13

### Feature

* Add improved table serializer and visualizer ([#328](https://github.com/docling-project/docling-core/issues/328)) ([`3b99879`](https://github.com/docling-project/docling-core/commit/3b998795b880b1fcc25d19111d405993b1ec0fa6))

## [v2.36.0](https://github.com/docling-project/docling-core/releases/tag/v2.36.0) - 2025-06-11

### Feature

* New labels for CVAT annotation ([#314](https://github.com/docling-project/docling-core/issues/314)) ([`aa430d3`](https://github.com/docling-project/docling-core/commit/aa430d377649a31f439cb63aa3c57a99e751a39f))

## [v2.35.0](https://github.com/docling-project/docling-core/releases/tag/v2.35.0) - 2025-06-11

### Feature

* Visualizer for table cells ([#325](https://github.com/docling-project/docling-core/issues/325)) ([`45667c7`](https://github.com/docling-project/docling-core/commit/45667c751bc0c3601635ea575ff204595c1ae4d5))

## [v2.34.2](https://github.com/docling-project/docling-core/releases/tag/v2.34.2) - 2025-06-10

### Fix

* Fix doc traversal for item deletion ([#324](https://github.com/docling-project/docling-core/issues/324)) ([`076ad2b`](https://github.com/docling-project/docling-core/commit/076ad2ba9bd551daf1ee6a0141d360a7be8a18bd))

## [v2.34.1](https://github.com/docling-project/docling-core/releases/tag/v2.34.1) - 2025-06-08

### Fix

* Warn when adding misplaced ListItem via API ([#321](https://github.com/docling-project/docling-core/issues/321)) ([`01b27b5`](https://github.com/docling-project/docling-core/commit/01b27b57b32c8a1a23e65ce3bf60cd1c027ca915))

## [v2.34.0](https://github.com/docling-project/docling-core/releases/tag/v2.34.0) - 2025-06-06

### Feature

* **doctags:** Add enclosing bbox to inline ([#302](https://github.com/docling-project/docling-core/issues/302)) ([`dcc198f`](https://github.com/docling-project/docling-core/commit/dcc198f7c6231fe8c781abe4a83194be2ee8d23b))
* Add subscript & superscript formatting ([#319](https://github.com/docling-project/docling-core/issues/319)) ([`ae96129`](https://github.com/docling-project/docling-core/commit/ae961299a5f729acecf1b2b346113ac23e8b97f0))
* Add table annotations ([#304](https://github.com/docling-project/docling-core/issues/304)) ([`d8a5256`](https://github.com/docling-project/docling-core/commit/d8a5256b2cb654ceb35a70be1b656ac7463ad335))

### Fix

* Fix misplaced list items ([#317](https://github.com/docling-project/docling-core/issues/317)) ([`c383f64`](https://github.com/docling-project/docling-core/commit/c383f64c44b4e1eb760d19d9422948fea127331c))

## [v2.33.1](https://github.com/docling-project/docling-core/releases/tag/v2.33.1) - 2025-06-04

### Fix

* New typer version with new click ([#315](https://github.com/docling-project/docling-core/issues/315)) ([`e17eabf`](https://github.com/docling-project/docling-core/commit/e17eabf0f92c3e3fde9f47fea083e44081bb9669))
* Support section_header levels in doctags deserialization ([#313](https://github.com/docling-project/docling-core/issues/313)) ([`defd49e`](https://github.com/docling-project/docling-core/commit/defd49efae08c0cc2ce002f847724b6d65bd1407))

## [v2.33.0](https://github.com/docling-project/docling-core/releases/tag/v2.33.0) - 2025-06-02

### Feature

* Add BoundingBox methods for overlap and union calculations ([#311](https://github.com/docling-project/docling-core/issues/311)) ([`c521766`](https://github.com/docling-project/docling-core/commit/c521766cb7eb0dfb7d2e1eb5befe3e7e13453e9a))

## [v2.32.0](https://github.com/docling-project/docling-core/releases/tag/v2.32.0) - 2025-05-27

### Feature

* Add annotations in MD & HTML serialization ([#295](https://github.com/docling-project/docling-core/issues/295)) ([`f067c51`](https://github.com/docling-project/docling-core/commit/f067c51c48d3ff69438ef9cc301f45a565b341ee))

### Fix

* **HybridChunker:** Refine `max_tokens` auto-detection ([#306](https://github.com/docling-project/docling-core/issues/306)) ([`87b72d6`](https://github.com/docling-project/docling-core/commit/87b72d653789847ae170110fbb551f34277f0399))

## [v2.31.2](https://github.com/docling-project/docling-core/releases/tag/v2.31.2) - 2025-05-22

### Fix

* Fix hybrid chunker legacy patching ([#300](https://github.com/docling-project/docling-core/issues/300)) ([`ebc356a`](https://github.com/docling-project/docling-core/commit/ebc356a787a404ca73dbe473d7d5e17fa4951954))

## [v2.31.1](https://github.com/docling-project/docling-core/releases/tag/v2.31.1) - 2025-05-20

### Fix

* **markdown:** Fix case of empty page break string ([#298](https://github.com/docling-project/docling-core/issues/298)) ([`c49a50e`](https://github.com/docling-project/docling-core/commit/c49a50e76ba74579350eb874c2b731490c00ea1f))

## [v2.31.0](https://github.com/docling-project/docling-core/releases/tag/v2.31.0) - 2025-05-18

### Feature

* Provide visualizer option in HTML split view ([#294](https://github.com/docling-project/docling-core/issues/294)) ([`6a7eb53`](https://github.com/docling-project/docling-core/commit/6a7eb537eb6a9f35c3ffa3d43ebbad4e5ce5ab9c))

## [v2.30.1](https://github.com/docling-project/docling-core/releases/tag/v2.30.1) - 2025-05-14

### Fix

* Updates for labels and methods to support document GT annotation ([#293](https://github.com/docling-project/docling-core/issues/293)) ([`aa957cf`](https://github.com/docling-project/docling-core/commit/aa957cf4b6bb083886dc51b716189d046c38005c))

## [v2.30.0](https://github.com/docling-project/docling-core/releases/tag/v2.30.0) - 2025-05-06

### Feature

* Add image group serialization in html ([#284](https://github.com/docling-project/docling-core/issues/284)) ([`7f83f1c`](https://github.com/docling-project/docling-core/commit/7f83f1ce84dd4a0ae479430187c193d96d545ba9))
* Adding the label picture_group ([#283](https://github.com/docling-project/docling-core/issues/283)) ([`2f0f121`](https://github.com/docling-project/docling-core/commit/2f0f12160b56808a068dd157a8acf3462fcb95c9))

### Fix

* Add unit flags to SegmentedPage ([#286](https://github.com/docling-project/docling-core/issues/286)) ([`ad88ecf`](https://github.com/docling-project/docling-core/commit/ad88ecf845e297a6a743fd8bf880ad7c0c9c502e))
* Update deserialization for better recovery ([#282](https://github.com/docling-project/docling-core/issues/282)) ([`511fb98`](https://github.com/docling-project/docling-core/commit/511fb98a03e60232c5bf2fdc629c936969b05e95))
* Include captions regardless of `traverse_pictures` flag ([#278](https://github.com/docling-project/docling-core/issues/278)) ([`7eb9fa9`](https://github.com/docling-project/docling-core/commit/7eb9fa96e632529dd5881e78121ad898b82c8bf3))
* Hashlib usage for FIPS ([#280](https://github.com/docling-project/docling-core/issues/280)) ([`4b967ab`](https://github.com/docling-project/docling-core/commit/4b967ab55c646719ac8b7194592c46e3acc2ef76))

## [v2.29.0](https://github.com/docling-project/docling-core/releases/tag/v2.29.0) - 2025-05-01

### Feature

* Promote serializers to stable API ([#276](https://github.com/docling-project/docling-core/issues/276)) ([`d05fe08`](https://github.com/docling-project/docling-core/commit/d05fe085468fa2548b46d90967038facbdb166b6))

### Fix

* Fix multi-provenance item visualization ([#277](https://github.com/docling-project/docling-core/issues/277)) ([`8677d6e`](https://github.com/docling-project/docling-core/commit/8677d6e9c67c1bac72c8f078fdcdc8891148f32a))
* Added return value for crop_text method in segmentedPdfPage Class ([#275](https://github.com/docling-project/docling-core/issues/275)) ([`591fe59`](https://github.com/docling-project/docling-core/commit/591fe59357192a05d0ad24310c149edda00c0af4))
* Make load_from_doctags method static ([#273](https://github.com/docling-project/docling-core/issues/273)) ([`8f85d05`](https://github.com/docling-project/docling-core/commit/8f85d056e8d58964180756572b37138cffef028a))

## [v2.28.1](https://github.com/docling-project/docling-core/releases/tag/v2.28.1) - 2025-04-25

### Fix

* Visualization of document pages without items ([#271](https://github.com/docling-project/docling-core/issues/271)) ([`a947440`](https://github.com/docling-project/docling-core/commit/a94744054509df8ba450629e8276c335b3a4d902))
* UnboundLocal variable ([#269](https://github.com/docling-project/docling-core/issues/269)) ([`d9709d0`](https://github.com/docling-project/docling-core/commit/d9709d0b124427e414abe8d7f7a3a89e649a7a44))

## [v2.28.0](https://github.com/docling-project/docling-core/releases/tag/v2.28.0) - 2025-04-23

### Feature

* Add tiktoken tokenizers support to HybridChunker ([#240](https://github.com/docling-project/docling-core/issues/240)) ([`763e136`](https://github.com/docling-project/docling-core/commit/763e1364ff0b95388696ccd3d69f150718012a3a))
* Add visualizers ([#263](https://github.com/docling-project/docling-core/issues/263)) ([`a258d52`](https://github.com/docling-project/docling-core/commit/a258d525e13fe1112ff1f0590fe5f4462feab7ff))

## [v2.27.0](https://github.com/docling-project/docling-core/releases/tag/v2.27.0) - 2025-04-16

### Feature

* Chart tabular data serialization for HTML serializer ([#258](https://github.com/docling-project/docling-core/issues/258)) ([`caa8aee`](https://github.com/docling-project/docling-core/commit/caa8aeefae81b893cd38bcc4349fe7112bd0eb24))

### Fix

* HTML serialization for single image documents ([#261](https://github.com/docling-project/docling-core/issues/261)) ([`d0a49da`](https://github.com/docling-project/docling-core/commit/d0a49da6de0da65275c709316bcdecaebdb6b883))
* **codecov:** Fix codecov argument and yaml file ([#260](https://github.com/docling-project/docling-core/issues/260)) ([`1af0721`](https://github.com/docling-project/docling-core/commit/1af07218e1496029693eb7dcebd6f4ac4451003d))
* Safer label color API ([#259](https://github.com/docling-project/docling-core/issues/259)) ([`159f61d`](https://github.com/docling-project/docling-core/commit/159f61d6d8ce79d5dad1d47af729019c73c68d62))

## [v2.26.4](https://github.com/docling-project/docling-core/releases/tag/v2.26.4) - 2025-04-14

### Fix

* Fix page breaking in case page starts with group ([#253](https://github.com/docling-project/docling-core/issues/253)) ([`928e5c5`](https://github.com/docling-project/docling-core/commit/928e5c504612f13a7ec5bc3381f81c581cb9691c))

## [v2.26.3](https://github.com/docling-project/docling-core/releases/tag/v2.26.3) - 2025-04-14

### Fix

* **deps:** Widen typer upper bound ([#252](https://github.com/docling-project/docling-core/issues/252)) ([`437aef0`](https://github.com/docling-project/docling-core/commit/437aef0a410dc3f501beafe02feb2857613f7b4f))

## [v2.26.2](https://github.com/docling-project/docling-core/releases/tag/v2.26.2) - 2025-04-14

### Fix

* Fix code handling in HTML serialization ([#251](https://github.com/docling-project/docling-core/issues/251)) ([`15d2f2c`](https://github.com/docling-project/docling-core/commit/15d2f2c1d5df9c73bbe3d616a17f5e5000393c46))

## [v2.26.1](https://github.com/docling-project/docling-core/releases/tag/v2.26.1) - 2025-04-11

### Performance

* Fix serialization performance ([#249](https://github.com/docling-project/docling-core/issues/249)) ([`98c60bb`](https://github.com/docling-project/docling-core/commit/98c60bb65b080d460c9d74c1332eb781f174ce5f))

## [v2.26.0](https://github.com/docling-project/docling-core/releases/tag/v2.26.0) - 2025-04-11

### Feature

* Add HTML serializer ([#232](https://github.com/docling-project/docling-core/issues/232)) ([`5d40600`](https://github.com/docling-project/docling-core/commit/5d406008f2f8afe3dbb70e97f3a70681ddeca057))
* Add serializer provider to chunkers ([#239](https://github.com/docling-project/docling-core/issues/239)) ([`23036e1`](https://github.com/docling-project/docling-core/commit/23036e17fae03f99d123781dfe0c5229b1daf59c))
* Integrate serialization API into chunkers ([#221](https://github.com/docling-project/docling-core/issues/221)) ([`5e4c0fd`](https://github.com/docling-project/docling-core/commit/5e4c0fd51fc410c4cd0f91e7566bfbdfc62b3695))
* Expose page number in Serialization API ([#238](https://github.com/docling-project/docling-core/issues/238)) ([`73b9941`](https://github.com/docling-project/docling-core/commit/73b99410a9bc0c039cd557a76657c56b9342eb0b))
* Markdown chart serializer (picture+table) ([#235](https://github.com/docling-project/docling-core/issues/235)) ([`0482bac`](https://github.com/docling-project/docling-core/commit/0482bacb5bd34051ea9f743ae968c2d12dba51fc))
* Support of DocTags charts (serialization and deserialization) ([#229](https://github.com/docling-project/docling-core/issues/229)) ([`e9259a5`](https://github.com/docling-project/docling-core/commit/e9259a5f8778a4a8ab814a4f75b64e41a1b52946))
* Added initial delete and insert methods in DoclingDocument ([#220](https://github.com/docling-project/docling-core/issues/220)) ([`f2fe1c1`](https://github.com/docling-project/docling-core/commit/f2fe1c1bc61159854af01e3dbad05690cf5a7a35))

### Fix

* Fix page filtering issue ([#247](https://github.com/docling-project/docling-core/issues/247)) ([`ab78e0b`](https://github.com/docling-project/docling-core/commit/ab78e0bd9ce2352c175c63f69e79ef9dbf0281b7))
* Propagate HTMLOutputStyle properly through ([#246](https://github.com/docling-project/docling-core/issues/246)) ([`587e67f`](https://github.com/docling-project/docling-core/commit/587e67f423c2c7ed432bccd0e9b5c9dce8747f95))
* Better `BoundingRectangle.angle` and `BoundingRectangle.angle_360` computation ([#237](https://github.com/docling-project/docling-core/issues/237)) ([`055742c`](https://github.com/docling-project/docling-core/commit/055742c2e809087562c39130345e33af10686169))
* DocTags import location fix for tables, pictures, captions ([#227](https://github.com/docling-project/docling-core/issues/227)) ([`a055e1a`](https://github.com/docling-project/docling-core/commit/a055e1a9f0a80ccf78e070f0b2179fede73ccf71))

### Performance

* Accelerate span deduplication ([#248](https://github.com/docling-project/docling-core/issues/248)) ([`26f639d`](https://github.com/docling-project/docling-core/commit/26f639d8b833a049cb33490876698b669345ac44))

## [v2.25.0](https://github.com/docling-project/docling-core/releases/tag/v2.25.0) - 2025-03-31

### Feature

* Allow images in doctags deserializer to be optional and support multipage ([#225](https://github.com/docling-project/docling-core/issues/225)) ([`e0943d2`](https://github.com/docling-project/docling-core/commit/e0943d24ec80d3973a1a30e6755e35695f49b432))

### Fix

* DivisionByZero in intersection_over_self ([#224](https://github.com/docling-project/docling-core/issues/224)) ([`2f380ab`](https://github.com/docling-project/docling-core/commit/2f380abd174624a1ac36c47257eba0a659413f01))
* Fix hyperlink deserialization ([#223](https://github.com/docling-project/docling-core/issues/223)) ([`57d26ee`](https://github.com/docling-project/docling-core/commit/57d26eed112815af39b5a89a71f2a28ffb6aad67))

## [v2.24.1](https://github.com/docling-project/docling-core/releases/tag/v2.24.1) - 2025-03-28

### Fix

* Automatic transformation of output cells bbox coord origin defined by input in get_cells_in_bbox ([#219](https://github.com/docling-project/docling-core/issues/219)) ([`8e0e9b7`](https://github.com/docling-project/docling-core/commit/8e0e9b72bf04fe4605ccfcbb1ec463e5fce87694))

## [v2.24.0](https://github.com/docling-project/docling-core/releases/tag/v2.24.0) - 2025-03-25

### Feature

* Expose MD page break & DocTags minification ([#213](https://github.com/docling-project/docling-core/issues/213)) ([`ff13a93`](https://github.com/docling-project/docling-core/commit/ff13a9385d91b51f3c01b6cfbde72a1d5ce7c4c9))
* Add document tokens from key value items ([#170](https://github.com/docling-project/docling-core/issues/170)) ([`db119f4`](https://github.com/docling-project/docling-core/commit/db119f46655f9b75bc55dd068b2c219ed2ff4332))
* Add DocTags serializers ([#192](https://github.com/docling-project/docling-core/issues/192)) ([`1f4d57e`](https://github.com/docling-project/docling-core/commit/1f4d57ed187c2b5e0a66e96e192ff985ab6e5c05))
* Add kv_item support for doctag to docling_document ([#188](https://github.com/docling-project/docling-core/issues/188)) ([`2371c11`](https://github.com/docling-project/docling-core/commit/2371c11b8f74628169a9bb377036511235070af0))

### Fix

* Enable caption serialization for all floating items ([#216](https://github.com/docling-project/docling-core/issues/216)) ([`e1d0597`](https://github.com/docling-project/docling-core/commit/e1d0597338aa2a9f2c2500484556b31ff649198d))
* Allow captions without holding item ([#215](https://github.com/docling-project/docling-core/issues/215)) ([`2efb71a`](https://github.com/docling-project/docling-core/commit/2efb71a0ca16d408ec6bc817d967688444c13a7e))
* Add 'text/csv' mimetype to _extra_mimetypes type list ([#210](https://github.com/docling-project/docling-core/issues/210)) ([`bc3f5d5`](https://github.com/docling-project/docling-core/commit/bc3f5d57c39a47007beca2c11008de058a65243d))
* Add handling for str filenames in save/load methods ([#205](https://github.com/docling-project/docling-core/issues/205)) ([`75d94ab`](https://github.com/docling-project/docling-core/commit/75d94abc3189278679a7661926218c19b00345f8))
* Markdown picture item export ([#207](https://github.com/docling-project/docling-core/issues/207)) ([`510649e`](https://github.com/docling-project/docling-core/commit/510649e51a7b3eec2640958f4217fac4c6da7514))
* DocTags support of furniture ([#209](https://github.com/docling-project/docling-core/issues/209)) ([`337ff74`](https://github.com/docling-project/docling-core/commit/337ff74dae59bab8742abc4fe449462a42f42d5b))

### Performance

* **serialization:** Cache excluded references ([#214](https://github.com/docling-project/docling-core/issues/214)) ([`bcace5d`](https://github.com/docling-project/docling-core/commit/bcace5df9f0fea901580c65c9eb5f80affb51b75))

## [v2.23.3](https://github.com/docling-project/docling-core/releases/tag/v2.23.3) - 2025-03-19

### Fix

* **markdown:** Fix ordered list numbering ([#200](https://github.com/docling-project/docling-core/issues/200)) ([`7ed4d22`](https://github.com/docling-project/docling-core/commit/7ed4d225b67dd41aa2c3e7c0d4b2b96f9e95114e))

## [v2.23.2](https://github.com/docling-project/docling-core/releases/tag/v2.23.2) - 2025-03-18

### Fix

* Add caption to the table in load_from_doctags ([#197](https://github.com/docling-project/docling-core/issues/197)) ([`5cee486`](https://github.com/docling-project/docling-core/commit/5cee4866143dd2c770cac5a44d525f1ce5b2c94d))

## [v2.23.1](https://github.com/docling-project/docling-core/releases/tag/v2.23.1) - 2025-03-17

### Fix

* New favicon url ([#191](https://github.com/docling-project/docling-core/issues/191)) ([`11eb1dc`](https://github.com/docling-project/docling-core/commit/11eb1dc5aa317c91f6558e93b44d3015b3cb4e98))

## [v2.23.0](https://github.com/docling-project/docling-core/releases/tag/v2.23.0) - 2025-03-13

### Feature

* Add serializers, text formatting, update Markdown export ([#182](https://github.com/docling-project/docling-core/issues/182)) ([`a7cdc87`](https://github.com/docling-project/docling-core/commit/a7cdc87411102b15da5459e0b5d00fbe966aea9d))
* Add data model types from docling-parse ([#186](https://github.com/docling-project/docling-core/issues/186)) ([`a86a4a3`](https://github.com/docling-project/docling-core/commit/a86a4a3aa36ad0e69835af3aeba381be39a99cb9))

## [v2.22.0](https://github.com/docling-project/docling-core/releases/tag/v2.22.0) - 2025-03-12

### Feature

* Add DoclingDocument.load_from_doctags method and DocTags data models ([#187](https://github.com/docling-project/docling-core/issues/187)) ([`c065c4c`](https://github.com/docling-project/docling-core/commit/c065c4c7c62f126879fdf78661521400779602af))
* Add document tokens for SMILES ([#176](https://github.com/docling-project/docling-core/issues/176)) ([`32398b8`](https://github.com/docling-project/docling-core/commit/32398b8ac0c909933b93fd6abea6979acbef8992))

## [v2.21.2](https://github.com/docling-project/docling-core/releases/tag/v2.21.2) - 2025-03-06

### Fix

* Suppress warning for missing fallback case ([#184](https://github.com/docling-project/docling-core/issues/184)) ([`ccde54a`](https://github.com/docling-project/docling-core/commit/ccde54aa2926281644e5c1f0c96b79db18f6bbc7))
* **doctags:** Fix code export ([#181](https://github.com/docling-project/docling-core/issues/181)) ([`53f6d09`](https://github.com/docling-project/docling-core/commit/53f6d099b05f295fea546010dc2faadc5b2c7ee2))
* **markdown:** Fix escaping in case of nesting ([#180](https://github.com/docling-project/docling-core/issues/180)) ([`834db4b`](https://github.com/docling-project/docling-core/commit/834db4bc664e010e10c4503e60be576ed7819e2c))
* **HybridChunker:** Remove `max_length` from tokenization ([#178](https://github.com/docling-project/docling-core/issues/178)) ([`419252c`](https://github.com/docling-project/docling-core/commit/419252c39b856c45e50326b4eff3c4a183ac8437))

## [v2.21.1](https://github.com/docling-project/docling-core/releases/tag/v2.21.1) - 2025-02-28

### Fix

* **markdown:** Fix handling of ordered lists ([#175](https://github.com/docling-project/docling-core/issues/175)) ([`349f7da`](https://github.com/docling-project/docling-core/commit/349f7daa0c20c861134cffb28177eaaf48b27ae5))

## [v2.21.0](https://github.com/docling-project/docling-core/releases/tag/v2.21.0) - 2025-02-27

### Feature

* Add inline groups, revamp Markdown export incl. list groups ([#156](https://github.com/docling-project/docling-core/issues/156)) ([`2abaf9b`](https://github.com/docling-project/docling-core/commit/2abaf9b53736187adec0266c5ed8b9acff008f6e))

### Fix

* **markdown:** Fix case of leading list ([#174](https://github.com/docling-project/docling-core/issues/174)) ([`c77c59b`](https://github.com/docling-project/docling-core/commit/c77c59bec09d4b8093771935393f558cf319ec29))
* Properly handle missing page image case for export_to_html ([#166](https://github.com/docling-project/docling-core/issues/166)) ([`4708f93`](https://github.com/docling-project/docling-core/commit/4708f933a7ef87e4637f5bea07e6e4f296abc51a))

## [v2.20.0](https://github.com/docling-project/docling-core/releases/tag/v2.20.0) - 2025-02-19

### Feature

* Introduce Key-Value and Forms items ([#158](https://github.com/docling-project/docling-core/issues/158)) ([`d622800`](https://github.com/docling-project/docling-core/commit/d6228007502fc1f27400059eae7bb768209c0a6f))

## [v2.19.1](https://github.com/docling-project/docling-core/releases/tag/v2.19.1) - 2025-02-17

### Fix

* Expose included_content_layers arg in export/save methods for MD+HTML ([#164](https://github.com/docling-project/docling-core/issues/164)) ([`c46995b`](https://github.com/docling-project/docling-core/commit/c46995bca39fbaa2a9d1fb68c5c9cb5beb6d6722))

## [v2.19.0](https://github.com/docling-project/docling-core/releases/tag/v2.19.0) - 2025-02-17

### Feature

* Redefine CodeItem as floating object with captions ([#160](https://github.com/docling-project/docling-core/issues/160)) ([`916323f`](https://github.com/docling-project/docling-core/commit/916323fb55274753aa1d6a4928388a35417f94b6))
* Implementation of doc tags ([#138](https://github.com/docling-project/docling-core/issues/138)) ([`f751b45`](https://github.com/docling-project/docling-core/commit/f751b45b62fb318929f8131ab82fa17db98e8e44))

### Fix

* Document Tokens (doc tags) clean up, fix iterate_items for content_layer ([#161](https://github.com/docling-project/docling-core/issues/161)) ([`58ed6c8`](https://github.com/docling-project/docling-core/commit/58ed6c8ab75ba179faf1598b9877662cdcc4c1d3))
* Fix inheritance of CodeItem for backward compatibility ([#162](https://github.com/docling-project/docling-core/issues/162)) ([`7267c3f`](https://github.com/docling-project/docling-core/commit/7267c3f5716d3f292592d3b11ddd2b0db4392c20))

## [v2.18.1](https://github.com/docling-project/docling-core/releases/tag/v2.18.1) - 2025-02-13

### Fix

* Update Pillow constraints ([#157](https://github.com/docling-project/docling-core/issues/157)) ([`a9afeda`](https://github.com/docling-project/docling-core/commit/a9afeda6d1251900142571f7bff3d00d871d5915))

## [v2.18.0](https://github.com/docling-project/docling-core/releases/tag/v2.18.0) - 2025-02-10

### Feature

* Add ContentLayer attribute to designate items to body or furniture ([#148](https://github.com/docling-project/docling-core/issues/148)) ([`786f0c6`](https://github.com/docling-project/docling-core/commit/786f0c68336a7b9cced5fb0cb66427b050955e32))

## [v2.17.2](https://github.com/docling-project/docling-core/releases/tag/v2.17.2) - 2025-02-06

### Fix

* Define LTR/RTL text direction in HTML export ([#152](https://github.com/docling-project/docling-core/issues/152)) ([`3cf31cb`](https://github.com/docling-project/docling-core/commit/3cf31cbe384e3f77a375aa057ef61d156d990b23))

## [v2.17.1](https://github.com/docling-project/docling-core/releases/tag/v2.17.1) - 2025-02-03

### Fix

* Image fallback for malformed equations ([#149](https://github.com/docling-project/docling-core/issues/149)) ([`eb9b4b3`](https://github.com/docling-project/docling-core/commit/eb9b4b39a1a2f81baf72d3fa3bbc7cd8ed594c1c))

## [v2.17.0](https://github.com/docling-project/docling-core/releases/tag/v2.17.0) - 2025-02-03

### Feature

* **HTML:** Fallback showing formulas as images ([#146](https://github.com/docling-project/docling-core/issues/146)) ([`23477f7`](https://github.com/docling-project/docling-core/commit/23477f76741b3593734287776fdf5e0761558c2d))
* **HTML:** Export formulas with mathml ([#144](https://github.com/docling-project/docling-core/issues/144)) ([`ed36437`](https://github.com/docling-project/docling-core/commit/ed36437346177b9249c98df3eb5ddeadef004c59))

### Fix

* Add html escape in md export and fix formula escapes ([#143](https://github.com/docling-project/docling-core/issues/143)) ([`c6590e8`](https://github.com/docling-project/docling-core/commit/c6590e83e28626e4a6b62fdbd270cb794bf10918))

## [v2.16.1](https://github.com/docling-project/docling-core/releases/tag/v2.16.1) - 2025-01-30

### Fix

* Add newline to md formula export ([#142](https://github.com/docling-project/docling-core/issues/142)) ([`d07a87e`](https://github.com/docling-project/docling-core/commit/d07a87e1fbc777cd6d01c7646d714a44a69bc123))

## [v2.16.0](https://github.com/docling-project/docling-core/releases/tag/v2.16.0) - 2025-01-29

### Feature

* Escape underscores that are within latex equations ([#137](https://github.com/docling-project/docling-core/issues/137)) ([`0d5cd11`](https://github.com/docling-project/docling-core/commit/0d5cd11326d8521360add6ffaa3de845bf72abe2))
* Add escaping_underscores option to markdown export ([#135](https://github.com/docling-project/docling-core/issues/135)) ([`c9739b2`](https://github.com/docling-project/docling-core/commit/c9739b2c6cf0686747fbda5331e1fd1a174bb91f))
* Added the geometric operations to BoundingBox ([#136](https://github.com/docling-project/docling-core/issues/136)) ([`f02bbae`](https://github.com/docling-project/docling-core/commit/f02bbaea47ebbfe98265f530b0b62dd2a6ac1ecd))

## [v2.15.1](https://github.com/docling-project/docling-core/releases/tag/v2.15.1) - 2025-01-21

### Fix

* Backward compatible add_text() ([#132](https://github.com/docling-project/docling-core/issues/132)) ([`7e45817`](https://github.com/docling-project/docling-core/commit/7e458179d8ec46017fd90114a55360daf419f926))

## [v2.15.0](https://github.com/docling-project/docling-core/releases/tag/v2.15.0) - 2025-01-21

### Feature

* Add CodeItem as pydantic type, update export methods and APIs ([#129](https://github.com/docling-project/docling-core/issues/129)) ([`c940aa5`](https://github.com/docling-project/docling-core/commit/c940aa5ca9b345333e3e95d8c0ec32ddfa227385))

### Fix

* Fix hybrid chunker token constraint ([#131](https://github.com/docling-project/docling-core/issues/131)) ([`b741eea`](https://github.com/docling-project/docling-core/commit/b741eeaab437781e36f9d356478ef525ef54867b))
* Always return a new bbox when changing origin ([#128](https://github.com/docling-project/docling-core/issues/128)) ([`841668f`](https://github.com/docling-project/docling-core/commit/841668f416f2079afc6f8ab07e5507aacce59de3))

## [v2.14.0](https://github.com/docling-project/docling-core/releases/tag/v2.14.0) - 2025-01-10

### Feature

* Dev/add labels for pictures-classes ([#127](https://github.com/docling-project/docling-core/issues/127)) ([`078cd61`](https://github.com/docling-project/docling-core/commit/078cd61b31c36bec553f64c411012e361683bd35))

## [v2.13.1](https://github.com/docling-project/docling-core/releases/tag/v2.13.1) - 2025-01-08

### Fix

* Restore proper string serialization of DocItemLabel ([#124](https://github.com/docling-project/docling-core/issues/124)) ([`a52bb88`](https://github.com/docling-project/docling-core/commit/a52bb88f78146a5777246d3fc04b04d0db1c1631))

## [v2.13.0](https://github.com/docling-project/docling-core/releases/tag/v2.13.0) - 2025-01-08

### Feature

* Add mapping to colors into DocItemLabel ([#123](https://github.com/docling-project/docling-core/issues/123)) ([`639f122`](https://github.com/docling-project/docling-core/commit/639f12226d4d413c5f95dc4989391a209cca1ae6))

### Fix

* Quote referenced URIs in markdown and html ([#122](https://github.com/docling-project/docling-core/issues/122)) ([`127dd2f`](https://github.com/docling-project/docling-core/commit/127dd2f6f8862e2c74f821cdb3a1995ee0a243cc))

## [v2.12.1](https://github.com/docling-project/docling-core/releases/tag/v2.12.1) - 2024-12-17

### Fix

* Fixes for legacy-doc handling ([#115](https://github.com/docling-project/docling-core/issues/115)) ([`b116c46`](https://github.com/docling-project/docling-core/commit/b116c465a2af6327cffa95de0745506404cb39f9))

## [v2.12.0](https://github.com/docling-project/docling-core/releases/tag/v2.12.0) - 2024-12-17

### Feature

* Added the new label comment_section in the groups ([#114](https://github.com/docling-project/docling-core/issues/114)) ([`5101dd8`](https://github.com/docling-project/docling-core/commit/5101dd8845dcfc098c7009556e7468478393ea5e))

### Fix

* Skip labels not included in the allow-list ([#113](https://github.com/docling-project/docling-core/issues/113)) ([`d147c25`](https://github.com/docling-project/docling-core/commit/d147c2565f635e851b73cd6b97cc78617372b57f))
* Always write with utf8 encoding ([#111](https://github.com/docling-project/docling-core/issues/111)) ([`268c294`](https://github.com/docling-project/docling-core/commit/268c294cc95abb36fc491521e39c7bf6e6a45abc))

## [v2.11.0](https://github.com/docling-project/docling-core/releases/tag/v2.11.0) - 2024-12-16

### Feature

* Add group labels for form and key-value areas ([#110](https://github.com/docling-project/docling-core/issues/110)) ([`aeaf89d`](https://github.com/docling-project/docling-core/commit/aeaf89de106201c53066c16963a9d6ba4467e51c))

## [v2.10.0](https://github.com/docling-project/docling-core/releases/tag/v2.10.0) - 2024-12-13

### Feature

* Add legacy to DoclingDocument utility ([#108](https://github.com/docling-project/docling-core/issues/108)) ([`b31e0a3`](https://github.com/docling-project/docling-core/commit/b31e0a3d05cbcf450a4d287484761fc447d3e2ec))
* Add DoclingDocument viewer to CLI ([#99](https://github.com/docling-project/docling-core/issues/99)) ([`9628d19`](https://github.com/docling-project/docling-core/commit/9628d19c24ed92834636973c9e272c9a21864604))
* Add default tokenizer to HybridChunker ([#107](https://github.com/docling-project/docling-core/issues/107)) ([`2591c70`](https://github.com/docling-project/docling-core/commit/2591c70c66d1615050f47d045c4bc6092f99ebad))

### Fix

* Improve doc item typing ([#105](https://github.com/docling-project/docling-core/issues/105)) ([`047a196`](https://github.com/docling-project/docling-core/commit/047a1960afbaed4613b8d305d8dff4988a97c2d9))
* Set origin when merging chunks ([#109](https://github.com/docling-project/docling-core/issues/109)) ([`b546c0a`](https://github.com/docling-project/docling-core/commit/b546c0a50d11152f0ad65a1bc59e33478bc11052))
* Add REFERENCE to exported labels and remove CAPTION ([#106](https://github.com/docling-project/docling-core/issues/106)) ([`a66b0bb`](https://github.com/docling-project/docling-core/commit/a66b0bb6f8d821bbad738c1bd9fc52317304579f))

## [v2.9.0](https://github.com/docling-project/docling-core/releases/tag/v2.9.0) - 2024-12-09

### Feature

* Utilities converting document formats ([#91](https://github.com/docling-project/docling-core/issues/91)) ([`437c498`](https://github.com/docling-project/docling-core/commit/437c498f77c71cce49c139a25e0803acde429b90))

### Fix

* **markdown:** Preserve underscores in image URLs during markdown export ([#98](https://github.com/docling-project/docling-core/issues/98)) ([`fd7529f`](https://github.com/docling-project/docling-core/commit/fd7529f4096ecc5c7809b884c5fef2df9818801f))

## [v2.8.0](https://github.com/docling-project/docling-core/releases/tag/v2.8.0) - 2024-12-06

### Feature

* Add hybrid chunker ([#68](https://github.com/docling-project/docling-core/issues/68)) ([`628ab67`](https://github.com/docling-project/docling-core/commit/628ab679cbcbf4d708619111cd391ff62dc9d080))

## [v2.7.1](https://github.com/docling-project/docling-core/releases/tag/v2.7.1) - 2024-12-06

### Fix

* Multimodal output ([#96](https://github.com/docling-project/docling-core/issues/96)) ([`2133af6`](https://github.com/docling-project/docling-core/commit/2133af61121d202a4df04ef9a28308b82d7c87cb))

## [v2.7.0](https://github.com/docling-project/docling-core/releases/tag/v2.7.0) - 2024-12-04

### Feature

* Export to OTSL method for docling doc tables ([#86](https://github.com/docling-project/docling-core/issues/86)) ([`180e294`](https://github.com/docling-project/docling-core/commit/180e294aada4d97ceeb61556b5f7f310bd078c5f))

## [v2.6.1](https://github.com/docling-project/docling-core/releases/tag/v2.6.1) - 2024-12-02

### Fix

* Fix circular import ([#87](https://github.com/docling-project/docling-core/issues/87)) ([`63e6c01`](https://github.com/docling-project/docling-core/commit/63e6c01863cbf8d71e1636f3dca8226f6bdf63e2))

## [v2.6.0](https://github.com/docling-project/docling-core/releases/tag/v2.6.0) - 2024-12-02

### Feature

* Extend source resolution with streams and workdir ([#79](https://github.com/docling-project/docling-core/issues/79)) ([`9a74d13`](https://github.com/docling-project/docling-core/commit/9a74d13fd60334bd0a4b4687fd5deaaf79b89001))
* Simple method to load DoclingDocument from .json files ([#71](https://github.com/docling-project/docling-core/issues/71)) ([`fc1cfb0`](https://github.com/docling-project/docling-core/commit/fc1cfb0fe02914f7c86e357909221ab143d74d4c))

### Fix

* Allow all url types in referenced exports ([#82](https://github.com/docling-project/docling-core/issues/82)) ([`3bd83bc`](https://github.com/docling-project/docling-core/commit/3bd83bcfc401f09ed07e7c7f20c51403bf6484d6))
* Even better style for HTML export ([#78](https://github.com/docling-project/docling-core/issues/78)) ([`8422ad4`](https://github.com/docling-project/docling-core/commit/8422ad4fbf6ed8372815e0fa9393951f04a759d5))

## [v2.5.1](https://github.com/docling-project/docling-core/releases/tag/v2.5.1) - 2024-11-27

### Fix

* Hotfix for TableItem.export_to_html args ([#76](https://github.com/docling-project/docling-core/issues/76)) ([`ae2f131`](https://github.com/docling-project/docling-core/commit/ae2f1317255938d102c716efaf2db6adbc724bd1))
* Artifacts dir double stem ([#75](https://github.com/docling-project/docling-core/issues/75)) ([`f93332b`](https://github.com/docling-project/docling-core/commit/f93332b402c1e175a2df3cad7c254b23591eea34))

## [v2.5.0](https://github.com/docling-project/docling-core/releases/tag/v2.5.0) - 2024-11-27

### Feature

* Adding HTML export to DoclingDocument, adding export of images in png with links to Markdown & HTML ([#69](https://github.com/docling-project/docling-core/issues/69)) ([`ef49fd3`](https://github.com/docling-project/docling-core/commit/ef49fd3f34ce140af20dff8cf48676df20a9502e))

## [v2.4.1](https://github.com/docling-project/docling-core/releases/tag/v2.4.1) - 2024-11-21

### Fix

* Temporarily force pydantic < 2.10 ([#70](https://github.com/docling-project/docling-core/issues/70)) ([`289b629`](https://github.com/docling-project/docling-core/commit/289b629dc9451678885ae30bbcc286290bed5d87))

## [v2.4.0](https://github.com/docling-project/docling-core/releases/tag/v2.4.0) - 2024-11-18

### Feature

* Add get_image for all DocItem ([#67](https://github.com/docling-project/docling-core/issues/67)) ([`9d7e831`](https://github.com/docling-project/docling-core/commit/9d7e831fb23c5069361bcb6be8d562f36393398b))
* Allow exporting a specific page to md. ([#63](https://github.com/docling-project/docling-core/issues/63)) ([`1a201bc`](https://github.com/docling-project/docling-core/commit/1a201bc65a32c88bae705b65998ab486b8a4302d))

## [v2.3.2](https://github.com/docling-project/docling-core/releases/tag/v2.3.2) - 2024-11-11

### Fix

* Fixed selection logic for a slice of the document ([#66](https://github.com/docling-project/docling-core/issues/66)) ([`dfdc76b`](https://github.com/docling-project/docling-core/commit/dfdc76bf55a1442d4321b577904c0b4748158b55))

## [v2.3.1](https://github.com/docling-project/docling-core/releases/tag/v2.3.1) - 2024-11-01

### Fix

* Include titles to chunk heading metadata ([#62](https://github.com/docling-project/docling-core/issues/62)) ([`bfeb2db`](https://github.com/docling-project/docling-core/commit/bfeb2db24b70550693911af6aee01db8c74d464a))

## [v2.3.0](https://github.com/docling-project/docling-core/releases/tag/v2.3.0) - 2024-10-29

### Feature

* Added pydantic models to store charts data (pie, bar, stacked bar, line, scatter) ([#52](https://github.com/docling-project/docling-core/issues/52)) ([`36b7bea`](https://github.com/docling-project/docling-core/commit/36b7bea53a291fdd8ffa5fc6cdbe4256d16c8710))

## [v2.2.3](https://github.com/docling-project/docling-core/releases/tag/v2.2.3) - 2024-10-29

### Fix

* Str representation of enum across python versions ([#60](https://github.com/docling-project/docling-core/issues/60)) ([`8528918`](https://github.com/docling-project/docling-core/commit/8528918ae24eb1e50b97935b1136e8e8e2d9717b))
* Title for export to markdown and add text_width parameter ([#59](https://github.com/docling-project/docling-core/issues/59)) ([`4993c34`](https://github.com/docling-project/docling-core/commit/4993c3403d0dac869033c38349b785e5c78ac1d9))

## [v2.2.2](https://github.com/docling-project/docling-core/releases/tag/v2.2.2) - 2024-10-26

### Fix

* Fix non-string table cell handling in chunker ([#58](https://github.com/docling-project/docling-core/issues/58)) ([`b5d07b2`](https://github.com/docling-project/docling-core/commit/b5d07b2fa5e865939b9b93a8582eb3207bc48249))

## [v2.2.1](https://github.com/docling-project/docling-core/releases/tag/v2.2.1) - 2024-10-25

### Fix

* Escaping underscore characters in md export ([#57](https://github.com/docling-project/docling-core/issues/57)) ([`c344d0f`](https://github.com/docling-project/docling-core/commit/c344d0fc63ac55068dac5846772e3369f71c771b))

## [v2.2.0](https://github.com/docling-project/docling-core/releases/tag/v2.2.0) - 2024-10-24

### Feature

* Add headers argument and a custom user-agents for http requests ([#53](https://github.com/docling-project/docling-core/issues/53)) ([`44941b5`](https://github.com/docling-project/docling-core/commit/44941b5591fe7db5a2b987f5d2b35785fab386db))

### Fix

* Fix resolution in case of URL without path ([#55](https://github.com/docling-project/docling-core/issues/55)) ([`2c88e56`](https://github.com/docling-project/docling-core/commit/2c88e56f8ccb5902457c1749c64c8de6cc963739))

## [v2.1.0](https://github.com/docling-project/docling-core/releases/tag/v2.1.0) - 2024-10-22

### Feature

* Improve markdown export of DoclingDocument ([#50](https://github.com/docling-project/docling-core/issues/50)) ([`328778e`](https://github.com/docling-project/docling-core/commit/328778ed036540ee5fdf0bb16a1b656e5122c5f0))
* Extend chunk meta with schema, version, origin ([#49](https://github.com/docling-project/docling-core/issues/49)) ([`d09fe7e`](https://github.com/docling-project/docling-core/commit/d09fe7ed44282b286f9c2588482e515bf40e0fca))

## [v2.0.1](https://github.com/docling-project/docling-core/releases/tag/v2.0.1) - 2024-10-18

### Fix

* Fix legacy doc ref ([#48](https://github.com/docling-project/docling-core/issues/48)) ([`e12d6a7`](https://github.com/docling-project/docling-core/commit/e12d6a70c383a8d3f0c3d73aa6c5eec62a0c3251))
* Add-mimetype-for-asciidocs-markdown ([#47](https://github.com/docling-project/docling-core/issues/47)) ([`0aab007`](https://github.com/docling-project/docling-core/commit/0aab0073bbeabe62b2a19e872e108438c199f6c0))

## [v2.0.0](https://github.com/docling-project/docling-core/releases/tag/v2.0.0) - 2024-10-16

### Feature

* Expose DoclingDocument as main type, move old typing to legacy ([#41](https://github.com/docling-project/docling-core/issues/41)) ([`03df97f`](https://github.com/docling-project/docling-core/commit/03df97fa73db2499682613ff17dff9fe996a1bdc))

### Breaking

* Expose DoclingDocument as main type, move old typing to legacy ([#41](https://github.com/docling-project/docling-core/issues/41)) ([`03df97f`](https://github.com/docling-project/docling-core/commit/03df97fa73db2499682613ff17dff9fe996a1bdc))

## [v1.7.2](https://github.com/docling-project/docling-core/releases/tag/v1.7.2) - 2024-10-09

### Fix

* Loosen pandas version ([#40](https://github.com/docling-project/docling-core/issues/40)) ([`aec1a41`](https://github.com/docling-project/docling-core/commit/aec1a41402d64c2c216923b40d4521f8d46540b7))

## [v1.7.1](https://github.com/docling-project/docling-core/releases/tag/v1.7.1) - 2024-10-07

### Fix

* Make doc metadata keys pure strings ([#38](https://github.com/docling-project/docling-core/issues/38)) ([`246627f`](https://github.com/docling-project/docling-core/commit/246627f4f6aef1121dd4211cc223f356a133c60e))
* Align chunk ref format with one used in Document ([#37](https://github.com/docling-project/docling-core/issues/37)) ([`b5592ad`](https://github.com/docling-project/docling-core/commit/b5592ad747a061cb6b47c86228063371a80a9b44))

## [v1.7.0](https://github.com/docling-project/docling-core/releases/tag/v1.7.0) - 2024-10-01

### Feature

* (experimental) introduce new document format ([#21](https://github.com/docling-project/docling-core/issues/21)) ([`688789e`](https://github.com/docling-project/docling-core/commit/688789ea751d75c15a6957dba4ba496b899e9d11))
* Add doc metadata extractor and ID generator classes ([#34](https://github.com/docling-project/docling-core/issues/34)) ([`b76780c`](https://github.com/docling-project/docling-core/commit/b76780c3b21a89d407b6afb5e72cd4f46dbcf569))
* Support heading as chunk metadata ([#36](https://github.com/docling-project/docling-core/issues/36)) ([`4bde515`](https://github.com/docling-project/docling-core/commit/4bde51528d23be9bed797030a75991f6acdb241f))

## [v1.6.3](https://github.com/docling-project/docling-core/releases/tag/v1.6.3) - 2024-09-26

### Fix

* Change order of JSON Schema to search mapper transformations ([#32](https://github.com/docling-project/docling-core/issues/32)) ([`a4ddd14`](https://github.com/docling-project/docling-core/commit/a4ddd142eef864c55b62c8815d38dbff14f4caa7))

## [v1.6.2](https://github.com/docling-project/docling-core/releases/tag/v1.6.2) - 2024-09-24

### Fix

* Remove duplicate captions in markdown ([#31](https://github.com/docling-project/docling-core/issues/31)) ([`a334b9f`](https://github.com/docling-project/docling-core/commit/a334b9fc721a2e1efc9f12b585cff17363875d57))

## [v1.6.1](https://github.com/docling-project/docling-core/releases/tag/v1.6.1) - 2024-09-24

### Fix

* Remove unnecessary package dependency ([#30](https://github.com/docling-project/docling-core/issues/30)) ([`e706d68`](https://github.com/docling-project/docling-core/commit/e706d686db159f6480439d214c85b1664f38e28f))

## [v1.6.0](https://github.com/docling-project/docling-core/releases/tag/v1.6.0) - 2024-09-23

### Feature

* Add figures in markdown export ([#27](https://github.com/docling-project/docling-core/issues/27)) ([`b843ae6`](https://github.com/docling-project/docling-core/commit/b843ae6688a20e68e2da59b2f68fd61f8d4beacb))

## [v1.5.0](https://github.com/docling-project/docling-core/releases/tag/v1.5.0) - 2024-09-20

### Feature

* Add export to doctags for document components ([#25](https://github.com/docling-project/docling-core/issues/25)) ([`891530f`](https://github.com/docling-project/docling-core/commit/891530f595dbf656bbc2708fb25a05aa1ec65afa))
* Add file source resolution utility ([#22](https://github.com/docling-project/docling-core/issues/22)) ([`752cbc3`](https://github.com/docling-project/docling-core/commit/752cbc3e89461fa633277cfe3887bc5a6fa5c2b0))

## [v1.4.1](https://github.com/docling-project/docling-core/releases/tag/v1.4.1) - 2024-09-18

### Fix

* Add export to xml and html ([#17](https://github.com/docling-project/docling-core/issues/17)) ([`9bc256e`](https://github.com/docling-project/docling-core/commit/9bc256e5bbbe02cc0a317bc2920c8e0becb3090c))

## [v1.4.0](https://github.com/docling-project/docling-core/releases/tag/v1.4.0) - 2024-09-18

### Feature

* Add table exporters ([#20](https://github.com/docling-project/docling-core/issues/20)) ([`2cc2429`](https://github.com/docling-project/docling-core/commit/2cc2429e2731998c3282ba133995439450f08574))

## [v1.3.0](https://github.com/docling-project/docling-core/releases/tag/v1.3.0) - 2024-09-11

### Feature

* Add hierarchical chunker ([#18](https://github.com/docling-project/docling-core/issues/18)) ([`9698d30`](https://github.com/docling-project/docling-core/commit/9698d30288df17ecde67f170848f1be47cd97d33))

## [v1.2.0](https://github.com/docling-project/docling-core/releases/tag/v1.2.0) - 2024-09-10

### Feature

* Added the XML export ([#16](https://github.com/docling-project/docling-core/issues/16)) ([`acdf816`](https://github.com/docling-project/docling-core/commit/acdf81608134c23969c9e620085f4fff4f42a12f))

## [v1.1.4](https://github.com/docling-project/docling-core/releases/tag/v1.1.4) - 2024-09-06

### Fix

* Validate_model() could be called with other types rather than dict ([#14](https://github.com/docling-project/docling-core/issues/14)) ([`235b2cd`](https://github.com/docling-project/docling-core/commit/235b2cd10b595c813c03db5b4effbc7cc2feaaf0))

### Documentation

* Update link to Docling ([#12](https://github.com/docling-project/docling-core/issues/12)) ([`aaf17fe`](https://github.com/docling-project/docling-core/commit/aaf17fe0f6eae7ee21c54c56fded05f24ec936b1))

## [v1.1.3](https://github.com/docling-project/docling-core/releases/tag/v1.1.3) - 2024-08-28

### Fix

* Use same base type for all components ([#10](https://github.com/docling-project/docling-core/issues/10)) ([`f450c8c`](https://github.com/docling-project/docling-core/commit/f450c8cbfd623bf5c7013bae956d23618004f43d))

## [v1.1.2](https://github.com/docling-project/docling-core/releases/tag/v1.1.2) - 2024-07-31

### Fix

* Make page number strictly positive ([#8](https://github.com/docling-project/docling-core/issues/8)) ([`ec3cff9`](https://github.com/docling-project/docling-core/commit/ec3cff97e5079251087cd7b4b42e8c509cd244f3))

## [v1.1.1](https://github.com/docling-project/docling-core/releases/tag/v1.1.1) - 2024-07-23

### Fix

* Set type to optional ([#7](https://github.com/docling-project/docling-core/issues/7)) ([`faf472c`](https://github.com/docling-project/docling-core/commit/faf472c1689746adc43e0ae8ef6d6e3fcf87c023))

### Documentation

* Revamp installation instructions ([#6](https://github.com/docling-project/docling-core/issues/6)) ([`3f77b2e`](https://github.com/docling-project/docling-core/commit/3f77b2e92c415c7290df8c4d534ba3455dbe62bd))

## [v1.1.0](https://github.com/docling-project/docling-core/releases/tag/v1.1.0) - 2024-07-18

### Feature

* Add document Markdown export ([#4](https://github.com/docling-project/docling-core/issues/4)) ([`d0ffc85`](https://github.com/docling-project/docling-core/commit/d0ffc85e0c2b49d201f5359c4dc4efb5cd5716b0))

## [v1.0.0](https://github.com/docling-project/docling-core/releases/tag/v1.0.0) - 2024-07-17

### Feature

* Trigger v1.0.0 release ([#3](https://github.com/docling-project/docling-core/issues/3)) ([`daece4c`](https://github.com/docling-project/docling-core/commit/daece4ceae363351072aa7e0adb91037e0dd7b66))

### Breaking

* trigger v1.0.0 release ([#3](https://github.com/docling-project/docling-core/issues/3)) ([`daece4c`](https://github.com/docling-project/docling-core/commit/daece4ceae363351072aa7e0adb91037e0dd7b66))

## [v0.0.1](https://github.com/docling-project/docling-core/releases/tag/v0.0.1) - 2024-07-17

### Fix

* Fix definition issues in record type ([#2](https://github.com/docling-project/docling-core/issues/2)) ([`656f563`](https://github.com/docling-project/docling-core/commit/656f56380f603c3de125f6c59554f26ac8cd0a78))

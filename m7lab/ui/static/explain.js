"use strict";
// Plain-language explanations for each result file, grouped by stage.
// Matched against the path inside results/ (first match wins).

const STAGES = [
  { n: 1, title: "Sentetik test", lead: "Gerçek veriye geçmeden önce, yıldız konumlarını bildiğimiz yapay görüntülerle yazılımın ne kadar doğru ölçtüğünü sınıyoruz. Cevabı bilinen bir sınav gibi." },
  { n: 2, title: "Sıcak pikseller ve yıldız tespiti", lead: "Gerçek fotoğrafları okuyup gökyüzü parlaklığını çıkarıyor, kalan noktalardan hangilerinin yıldız olduğunu buluyoruz." },
  { n: 3, title: "Kayma ölçümü", lead: "Kamera sabitken Dünya döndüğü için yıldızlar görüntüde yavaşça kayar. Bu kaymanın hızını ölçüp astronomik olarak olması gerekenle karşılaştırıyoruz." },
  { n: 4, title: "Plate solving", lead: "Her fotoğrafı yıldız kataloğuyla eşleştirip gökyüzünün tam olarak neresine bakıldığını ve bir pikselin gökte kaç açı saniyesi tuttuğunu buluyoruz." },
  { n: 5, title: "Rapor", lead: "Bütün ölçümler bir araya getirilir; CR2 ile JPEG karşılaştırılır." },
];

const EXPLAIN = [
  { re: /synth\/centroid_error_vs_snr\.png$/, stage: 1, title: "Merkez bulma hatası – parlaklığa göre",
    what: "Yapay yıldızların merkezini yazılımımız ne kadar yanlış buluyor, onu gösterir. Yatay eksen yıldızın gürültüye göre ne kadar belirgin olduğu (SNR), dikey eksen piksel cinsinden hata.",
    expect: "Yıldız belirginleştikçe (sağa gittikçe) çizgiler aşağı inmeli. Noktalı çizgi fiziğin izin verdiği en iyi değerdir; bizim çizgimiz ona yakın olmalı ama altına inemez.",
    meaning: "Belirgin yıldızlarda hata pikselin onda biri kadar küçükse, gerçek veride kaymayı rahatça ölçebiliriz. Sağ grafik, eşikli yöntemin (tcog_t2) düz yöntemden daha iyi olduğunu ve neden onu seçtiğimizi gösterir." },
  { re: /synth\/centroid_sweep\.csv$/, stage: 1, title: "Tarama tablosu",
    what: "Yukarıdaki grafiğin sayısal hali: her yıldız genişliği ve parlaklık için ortalama hata.",
    expect: "rms_axis_px sütunu SNR arttıkça küçülmeli.", meaning: "Rapordaki simülasyon tablosu buradan alınır." },
  { re: /synth\/synth_summary\.json$/, stage: 1, title: "Bilinen kayma denemesi",
    what: "Yapay olarak iki kare arasında yıldızları bilinen bir miktar kaydırıp yazılımın bu kaymayı ne kadar doğru bulduğunu ölçer.",
    expect: "Hata çok küçük olmalı (pikselin yüzde biri civarı).", meaning: "Tek tek yıldızlar gürültülü olsa da çok sayıda yıldızın ortancasını almak kaymayı çok hassas verir." },

  { re: /hotpix_mask\.png$/, stage: 2, title: "Sıcak piksel haritası",
    what: "Kamera sensöründe bozuk, hep parlak görünen pikselleri gösterir. Yıldızlar kayarken bunlar yerinde kalır; böyle ayırt ediyoruz.",
    expect: "Az sayıda dağınık nokta. Sağdaki histogram hızla azalmalı: piksellerin çoğu yalnızca bir-iki karede (bir yıldız geçerken) parlak olur.",
    meaning: "Çok az sıcak piksel çıkması, 2 saniyelik kısa pozlamada bunun sorun olmadığını gösterir. Bulunanlar yıldız sanılmasın diye maskelenir." },
  { re: /hotpix_info\.json$/, stage: 2, title: "Sıcak piksel sayıları", what: "Haritanın sayısal özeti.", expect: "hot_pixels küçük bir sayı.", meaning: "Raporda 'sıcak piksel oranı' olarak geçer." },
  { re: /background_sample\.png$/, stage: 2, title: "Gökyüzü parlaklığı",
    what: "Sol: şehir ışığından gelen arka plan parlaklığı. Sağ: bu arka plandaki gürültü (titreşim) miktarı.",
    expect: "Yumuşak bir renk geçişi; ufka (şehre) yakın taraf daha parlak.",
    meaning: "Bu parlaklığı çıkarınca geriye yıldızlar kalır. Gürültü ne kadar büyükse sönük yıldızları bulmak o kadar zor." },
  { re: /detect_sample\.png$/, stage: 2, title: "Bulunan yıldızlar",
    what: "Bir fotoğrafta yazılımın yıldız diye işaretlediği noktalar (kırmızı çember). Sağda yakın çekim.",
    expect: "Çemberler gerçek yıldızların üstünde olmalı. Çok parlak yıldızlar (ör. Hamal) bilerek işaretlenmez, çünkü taşmış (doymuş) yıldızın merkezi güvenilmez.",
    meaning: "Boş yerde çok çember varsa bunlar gürültüdür; sonraki adımdaki kareler arası eşleme gerçek yıldızları ayıklar. JPEG'de bu daha fazladır çünkü kamera görüntüyü işler." },
  { re: /detect_sample\.json$/, stage: 2, title: "Tespit sayıları",
    what: "Üç farklı hassasiyet eşiğinde (k=3, 5, 8) kaç yıldız bulunduğu ve başka bir kütüphaneyle (sep) karşılaştırma.",
    expect: "Eşik büyüdükçe yıldız sayısı azalır ama kalanlar daha güvenilirdir. sep ile ortalama fark çok küçük olmalı.",
    meaning: "Kendi merkez bulma kodumuzun bağımsız bir araçla uyumlu olduğunu gösterir." },

  { re: /frames\.csv$/, stage: 3, title: "Kare kare ölçümler",
    what: "Her fotoğraf için zaman, yıldız sayısı ve referans kareye göre kayma miktarı.",
    expect: "Kayma (dx, dy) zamanla düzgün biçimde artmalı.", meaning: "Grafiklerin ve kayma hızının ham verisidir." },
  { re: /drift\.json$/, stage: 3, title: "Kayma hızı sonucu",
    what: "Yıldızların görüntüde saniyede kaç piksel kaydığı. Hem kamera saatiyle (EXIF) hem de '8 saniyede bir çekim' varsayımıyla hesaplandı.",
    expect: "EXIF zamanıyla bulunan hız, teorik değere (yaklaşık 13,8 açı saniyesi/saniye) çok yakın olmalı.",
    meaning: "Yakınsa, görüntüden kayma ölçme zincirimiz doğru çalışıyor demektir; bu M7'nin temel işi. 8 s varsayımı yanlış sonuç verir çünkü kamera aslında 8,93 saniyede bir çekmiş." },

  { re: /solved_frame\.png$|fig_solved_(raw|jpg)\.png$/, stage: 4, title: "Çözülmüş gerçek kare",
    what: "Ortadaki fotoğraf, plate solving sonucuyla işaretlenmiş: RA/Dec ızgarası, adı bilinen yıldızlar (SIMBAD konumları), M7'nin eşleştirdiği yıldızlar, kuzey/doğu okları ve seri boyunca yıldız kayması.",
    expect: "Sarı halkalar tam olarak parlak yıldızların (Hamal, Sheratan…) üstüne oturmalı; kırmızı ok batıyı (E okunun tersini) göstermeli.",
    meaning: "Halkalar yıldızların üstündeyse ASTAP çözümü ve bizim piksel dönüşümlerimiz doğrudur. DDR için en anlaşılır şekil budur." },
  { re: /(^|\/)solve\/.*\.(png|csv|json)$/, stage: 4, title: "Plate solving sonucu",
    what: "Her fotoğrafın gökyüzündeki tam konumu, ölçeği ve çözümün ne kadar sürdüğü.",
    expect: "Çözümlerin neredeyse hepsi başarılı olmalı. Merkezin sağ açıklığı (RA) zamanla düzgün artmalı, yükselimi (Dec) sabit kalmalı.",
    meaning: "RA'nın artış hızı Dünya'nın dönüş hızına eşitse, sistem gökyüzünü doğru tanıyor demektir. Ölçekten lensin gerçek odak uzaklığı da çıkar." },
  { re: /ra.*(time|zaman).*\.png$|ra_vs_t.*\.png$/i, stage: 4, title: "RA – zaman",
    what: "Kadraj merkezinin gökyüzü koordinatının zamanla değişimi.",
    expect: "Noktalar sidereal (yıldız günü) eğim çizgisinin üstünde dizilmeli.", meaning: "Kamera sabitken gök döndüğü için bu bağımsız bir saat kontrolüdür." },

  { re: /summary\.md$/, stage: 5, title: "Özet rapor",
    what: "Test koşulları, ölçülen ve beklenen değerler, hata yüzdeleri ve sınırlamalar.",
    expect: "Her sayının yanında nereden geldiği yazmalı.", meaning: "DDR'ye aktarılacak metnin kaynağıdır." },
  { re: /resid/i, stage: 5, title: "Artıklar",
    what: "Ölçülen kaymanın düz çizgiden ne kadar saptığı.",
    expect: "Sıfır etrafında rastgele dağılmalı; belirgin bir eğri varsa yıldız yolunun eğriselliğinden gelir.",
    meaning: "Bu saçılma, ölçüm gürültümüzün büyüklüğünü gösterir." },
  { re: /(dx|dy|drift).*\.png$/i, stage: 5, title: "Kayma – zaman grafiği",
    what: "Yıldızların zamanla ne kadar kaydığı ve buna oturtulan düz çizgi.",
    expect: "Noktalar çizginin üstünde, düzgün.", meaning: "Çizginin eğimi kayma hızıdır." },
  { re: /(fwhm|ellip).*\.png$/i, stage: 5, title: "Yıldız boyutu ve şekli",
    what: "Yıldızların ne kadar geniş (odak) ve ne kadar uzamış (iz) olduğu.",
    expect: "Genişlik küçük ve kareler arasında benzer; hafif uzama normal (2 s'de yıldız biraz kayar).",
    meaning: "Odak ayarının iyi olup olmadığını gösterir." },
  { re: /compar|raw_vs_jpg|jpg_vs_raw/i, stage: 5, title: "CR2 – JPEG karşılaştırması",
    what: "Aynı analizin ham dosya ve JPEG ile sonuçları yan yana.",
    expect: "CR2 daha temiz, JPEG daha hızlı/küçük olabilir.", meaning: "Raspberry Pi'de hangisini kullanacağımıza karar verdirir." },
];

function explainFor(path) {
  const e = EXPLAIN.find((x) => x.re.test(path));
  if (e) return e;
  const m = path.match(/^(raw|jpg)\/(solve)\//) ? 4 : path.startsWith("synth/") ? 1 : 5;
  return { stage: m, title: path.split("/").pop(), what: "", expect: "", meaning: "" };
}

function sourceOf(path) {
  if (path.startsWith("raw/")) return "CR2";
  if (path.startsWith("jpg/")) return "JPEG";
  return "";
}

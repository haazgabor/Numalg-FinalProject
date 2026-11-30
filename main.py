import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from matplotlib.colors import LinearSegmentedColormap

'''
This function adds wavelength dependent gaussian noise to the original signal.
The relative error depends on the original intensity at a given wavelength.
Since at lower intensities less photons are measured the relative error is higher
at lower inetsities while lower at higher intensities. This phenomena is represented by this 
function.
'''
def add_noise(I, noise_factor=0.03):
    #standard deviation at each wavelength
    sigma=noise_factor*np.sqrt(I/np.max(I))

    noise=np.random.normal(loc=0,scale=sigma,size=len(I))

    I_noisy=I/np.max(I)+noise

    return I_noisy*I

'''This function uses Wien's law to estimate the temperature 
of a star based on the wavelength of maximum emission.'''

def estimate_temperature(wavelengths, flux):
    b = 2.898e-3
    max_index = np.argmax(flux)
    lambda_max = wavelengths[max_index]
    temperature= b / lambda_max

    return temperature

"""
This function identifes the elements present in a star based 
on the detected absorption lines and the 
reference absorption lines of the given elements.
"""

def identify_elements(detected_wavelengths,absorption_lines,tolerance=0.05e-9):
    identified = {}

    for element, reference_lines in absorption_lines.items():
        for reference in reference_lines:
            for detected in detected_wavelengths:
                difference = abs(detected - reference)
                if difference <= tolerance:
                    if element not in identified:
                        identified[element] = []
                    identified[element].append({"observed": detected,"reference": reference,"difference": difference})

    return identified

"""This function detects the absorption lines in a given spectrum
 by finding the local minima in the flux data."""

def detect_spectral_lines(wavelengths, flux):
    #find absorption lines
    peaks, properties = find_peaks(-flux, prominence=0.01,distance=5)

    #get wavelength and intensity of detected lines
    detected_wavelengths = wavelengths[peaks]
    detected_intensities = flux[peaks]

    return detected_wavelengths, detected_intensities

"""This function simulates the spectrum of a star
 by randomly generating a metalicity and temperature for the star
 , calculating its chemical decomposition, and generating its spectrum 
 based on the black body radiation and absorption lines of the elements 
 present in the star's atmosphere."""

def sim_random_star(sun_decomp,sun_radius, sun_metal_content, atomic_mass, optical_depth_coefs, absorption_lines):
    sigma=5.670374419e-8
    #randomly generates a metalicity and temperature for the star

    metalicity=np.random.uniform(-2,0.5)
    T=np.random.uniform(2000,10000)
    roll1=np.random.uniform(1,1001)
    if roll1<=762:
        T=np.random.uniform(2400,3700)
    elif roll1<=882:
         T=np.random.uniform(3700,5200)
    elif roll1<=962:
         T=np.random.uniform(5200,6000)
    elif roll1<=992:
         T=np.random.uniform(6000,7500)
    elif roll1<=998:
         T=np.random.uniform(7500,10000)
    else:
         T=np.random.uniform(10000,30000)

    '''
    Generating theradius of a star. Since the probability of different radius
    values isn't uniform in the universe we break the possible radius range into 
    smaller ones which are assumed to have the same probability. The radius ranges
    from which we pick a value is choosen according to their approximate occurance
    probabilty
    '''
    roll2=np.random.uniform(1,1001)
    if roll2<=600:
        radius=np.random.uniform(0.08,0.5)*sun_radius
    elif roll2<=780:
        radius=np.random.uniform(0.5,0.8)*sun_radius
    elif roll2<=930:
        radius=np.random.uniform(0.8,1.5)*sun_radius
    elif roll2<=985:
        radius=np.random.uniform(1.5,5)*sun_radius
    elif roll2<=999:
        radius=np.random.uniform(5,50)*sun_radius
    else:
        radius=np.random.uniform(50,1000)*sun_radius

    luminosity= 4*np.pi*radius**2*sigma*T**4
    
    #calculates the chemical decomp of the random star
    star_decomp=star_decomposition(metalicity,sun_decomp,sun_metal_content)

    #generates the spectrum of the star
    wavelnegths, intensities = stellar_spectrum(T,star_decomp, atomic_mass, optical_depth_coefs, absorption_lines)
    return wavelnegths, intensities, T, metalicity, star_decomp, luminosity



'''
This function simulates the chemical decomposition of a star.
There's a connection between the fraction of He
and fraction of metals in a star and we assume the ratio of different metals found in
a star are similar to the Sun.
'''
def star_decomposition(metalicity,sun_decomp,sun_metal_content):
    #primal He content of the universe:
    Yp=0.247

    #ratio of He and metal creation:
    a=1.5

    #metal to H ratio of the star:
    r=(sun_metal_content/sun_decomp["H"])*10**(metalicity)

    #metal content of the star:
    Z=r*(1-Yp)/(1+r*(a+1))

    #He content of the star:
    Y=Yp+a*Z

    #H content of the star:
    X=1-Z-Y

    star_decomp=sun_decomp.copy()
    for element, fraction in sun_decomp.items():
        if element=="H":
            star_decomp["H"]=X
        elif element=="He":
            star_decomp["He"]=Y
        else:
            star_decomp[element]=(sun_decomp[element]/sun_metal_content)*Z
    return star_decomp

'''
This function generates the electromagnetic spectrum emitted by a star 
simulated as an ideal black body whose radiation is partially absorbed by the elements found in the stars
atmosphere.
'''
def stellar_spectrum(T,star_decomp, atomic_mass, optical_depth_coefs, absorption_lines):
    #defining constants
    h=6.62607015*10**(-34)
    c=299792458
    e=2.718281828459045
    kb=1.380649*10**(-23)
    lambda_max=1700*10**-9
    lambda_min=10*10**-9
    steps=1000
    sigma=1400000
    lambdas=np.linspace(lambda_min,lambda_max,steps)
    I=np.array([])
    #creating the Gaussian dips:
    for i in lambdas:
        I=np.append(I,(2*h*c**2/i**5)*(1/np.expm1(h*c/(kb*T*i))))
        for element, fraction in star_decomp.items():
            Ai=(1-e**(-optical_depth_coefs[element]*star_decomp[element]))

            for wavelength in absorption_lines[element]:
                width=(wavelength/c)*(kb*T/atomic_mass[element]+sigma**2)**0.5
                deltaI=Ai*e**(-(i-wavelength)**2/(2*width**2))
                I[-1]=I[-1]*(1-deltaI)

    I_max=np.max(I)
    I=I/I_max
    return lambdas,I


def galaxy_spectrum(stars, star_count, radial_velocity):
    c=299792458
    weights = np.empty(star_count, dtype=object)
    wavelengths = stars[0]["wavelengths"]

    luminosity_sum=0
    for i in range(star_count):
        luminosity_sum+=stars[i]["luminosity"]
    for i in range(star_count):
        weights[i]=stars[i]["luminosity"]/luminosity_sum
    data_len=len(stars[0]["wavelengths"])
    galaxy_intensities=np.zeros(data_len)
    for i in range(star_count):
        galaxy_intensities+=stars[i]["intensities"]*weights[i]

    #redshift:
    beta=radial_velocity/c

    z=np.sqrt((1+beta)/(1-beta))-1
    emitted_wavelengths = wavelengths / (1 + z)

    redshifted_intensities = np.interp(emitted_wavelengths,wavelengths,galaxy_intensities,left=0,right=0)

    redshifted_intensities /= (1 + z)**5

    return wavelengths, redshifted_intensities



#photosphere composition of the sun (percentage by number of atoms): H, He, Na, Mg, Ca, Fe
sun_decomp={"H":0.92,"He":0.078,"Na":0.000002,"Mg":0.00003,"Ca":0.0000021,"Fe":0.00003}

atomic_mass={"H":1.673*10**-27, "He":6.64*10**-27, "Na":3.82*10**-26, "Mg":4.03*10**-26, "Ca":6.655*10**-26, "Fe":9.27*10**-26}

#For the simulation the absorption properties of elements are simplified to K*X
#where X is the abundance and K is the absorption coefficient which represents the
#the tendency of absorption by a given element. These are the values of the K coefficients: 
optical_depth_coefs={"H":1, "He":11.75, "Na":575000, "Mg":29499, "Ca":478469, "Fe":35461}
absorption_lines = {"H":[656.28*10**-9],"He":[587.56*10**-9],"Na":[588.995*10**-9, 589.592*10**-9],"Mg":[516.73*10**-9],"Ca":[393.37*10**-9, 396.85*10**-9],"Fe":[438.35*10**-9, 495.76*10**-9, 526.95*10**-9]}

#precalculated value from the suns decomposition
sun_metal_content=3.341*10**-4

sun_radius=695700000




star_count=10
radial_velocity=5000e3
stars = np.empty(star_count, dtype=object)
for i in range(star_count):
    stars[i]={}
    stars[i]["wavelengths"], stars[i]["intensities"],stars[i]["temperature"], stars[i]["metalicity"], stars[i]["decomposition"], stars[i]["luminosity"]= sim_random_star(sun_decomp, sun_radius,sun_metal_content,atomic_mass,optical_depth_coefs,absorption_lines)
    stars[i]["intensities"]=add_noise(stars[i]["intensities"])

print("True temperature:", stars[0]["temperature"])
print("True metallicity:", stars[0]["metalicity"])
print("True composition:", stars[0]["decomposition"])

plt.plot(stars[0]["wavelengths"],stars[0]["intensities"])
plt.show()


'''
plotting the galaxy spectrum at different radial velocities
'''
velocities=[0,500,1000,2000,5000,10000,20000]

cmap=LinearSegmentedColormap.from_list("blue_to_red",["blue","red"])

colors=cmap(np.linspace(0,1,len(velocities)))

for velocity,color in zip(velocities,colors):
    wavelengths,intensities=galaxy_spectrum(stars,star_count,velocity*1000)
    plt.plot(wavelengths,intensities,color=color,label=f"{velocity} km/s")

plt.legend()
plt.show()
    

'''
Demonstrating the fitting capabilities
'''

estimated_T=estimate_temperature(stars[0]["wavelengths"],stars[0]["intensities"])
detected_wavelength, detected_intensities=detect_spectral_lines(stars[0]["wavelengths"],stars[0]["intensities"])
identified_elements=identify_elements(detected_wavelength,absorption_lines)

print("From analysis:")
print("estimated temperature:",estimated_T)
print("Absorbtion lines:",detected_wavelength)
print("Intensity of the absorbtion lines:", detected_intensities)

print("Elements identified:")
for element,wavelengths in identified_elements.items():
    print(element, wavelengths)

